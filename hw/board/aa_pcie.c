// Host PCIe driver for the Catapult v2 Awake-Asleep full-model FPGA card (aa_card, ID 0xAA060001..3).
// Supports PCIe Gen2 x8 PIO + pure-userspace Hugepage Bus-Master DMA (ID >= 0xAA060003) +
// Strata-style Host-RAM cold-expert streaming (512 x 2 MiB = 1 GiB hardware A2P scatter-gather).
//
// Compile on the FPGA host: cc -O3 -mavx2 -mfma -fopenmp -o aa_pcie aa_pcie.c -lm
//
// Usage:
//   sudo ./aa_pcie status [resource0]
//   sudo ./aa_pcie test-ddr3 [resource0]
//   sudo ./aa_pcie test-dma [resource0]
//   sudo ./aa_pcie verify <bundle_dir> [resource0]
//   sudo ./aa_pcie verify-hybrid <bundle_dir> <hot_layers> [resource0]
//   sudo ./aa_pcie load-full <bundle_dir> [resource0]
//   sudo ./aa_pcie serve [resource0]
//   sudo ./aa_pcie gen <bundle_dir> <ntok> <temp> <id0,id1,...> [resource0]
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif

#define BAR_SIZE   (1u << 18)          // 256 KiB BAR0 (0x00000..0x1FFFF aa_host, 0x20000..0x23FFF Cra)
#define CRA_A2P_W  0x8400u             // BAR0 word offset of Cra A2P table (byte 0x21000, 512 x 8B)
#define HP_SIZE_2M (2ULL << 20)        // 2 MiB Linux hugepage (v4: ID=0xAA06_0003, PASS_THRU_BITS=21)
#define HP_SIZE_1G (1ULL << 30)        // 1 GiB Linux hugepage (v5: ID=0xAA06_0004, PASS_THRU_BITS=30)
#define MAX_HP     512

static volatile uint32_t *bar;
static uint32_t card_id = 0;

// Multi-card chain (daemon only): one model split across cards, card k running layers
// [6k, 6k+6). The token vector goes host -> card 0 -> host -> card 1 ... -> host.
// bar/card_id always point at the selected card, so every single-card helper still works.
#define MAX_CARDS 8
static volatile uint32_t *bars[MAX_CARDS];
static uint32_t card_ids[MAX_CARDS];
// phys[k] = first chain position on the same card. A card may be listed more than once for a
// one-card dry run of a chain (`daemon DIR res,res,res`): its stages then share one DMA channel
// and run whatever slice that card holds, so the text is wrong but the path and timing are real.
static int phys[MAX_CARDS];
static int n_cards = 1;
static inline void sel(int k) { bar = bars[k]; card_id = card_ids[k]; }

static inline uint32_t rd(uint32_t w) { return bar[w]; }
static inline void wr(uint32_t w, uint32_t v) { bar[w] = v; }
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// The engine runs on the DDR3 AFI clock, not necessarily 200 MHz.
// Override for reporting only (for example AA_AFI_MHZ=166.667).
static double afi_mhz(void) {
    const char *s = getenv("AA_AFI_MHZ");
    if (!s || !*s) return 200.0;
    char *end = NULL;
    double mhz = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(mhz) || mhz <= 0.0) {
        fprintf(stderr, "WARNING: invalid AA_AFI_MHZ='%s'; using 200 MHz\n", s);
        return 200.0;
    }
    return mhz;
}

static int readhex(const char *p, const char *name) {
    char f[512];
    snprintf(f, sizeof f, "%s/%s", p, name);
    FILE *fp = fopen(f, "r");
    if (!fp) return -1;
    unsigned v = 0;
    if (fscanf(fp, "%x", &v) != 1) v = 0;
    fclose(fp);
    return (int)v;
}

static int find_dev(char *out, size_t n) {
    DIR *d = opendir("/sys/bus/pci/devices");
    struct dirent *e;
    if (!d) return -1;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char p[300];
        snprintf(p, sizeof p, "/sys/bus/pci/devices/%s", e->d_name);
        if (readhex(p, "vendor") == 0x1172 && readhex(p, "device") == 0x00a7) {
            snprintf(out, n, "%s", p);
            closedir(d);
            return 0;
        }
    }
    closedir(d);
    return -1;
}

static void enable_bus_master(const char *dev_dir) {
    char cfg[400];
    snprintf(cfg, sizeof cfg, "%s/config", dev_dir);
    int fd = open(cfg, O_RDWR);
    if (fd < 0) return;
    uint16_t cmd = 0;
    if (pread(fd, &cmd, 2, 4) == 2) {
        uint16_t want = cmd | 0x0006u; // Memory Space + Bus Master
        if (want != cmd) (void)pwrite(fd, &want, 2, 4);
    }
    close(fd);
}

static int open_bar(const char *res_arg) {
    char dev[300], res[400];
    if (res_arg) {
        snprintf(res, sizeof res, "%s", res_arg);
        // Derive device dir if res_arg ends with /resource0
        char *sl = strrchr(res, '/');
        if (sl && !strcmp(sl, "/resource0")) {
            size_t len = (size_t)(sl - res);
            if (len < sizeof dev) {
                memcpy(dev, res, len);
                dev[len] = '\0';
                enable_bus_master(dev);
            }
        }
    } else {
        if (find_dev(dev, sizeof dev)) {
            fprintf(stderr, "ERROR: no 1172:00a7 PCI device found\n");
            return -1;
        }
        char en[400];
        snprintf(en, sizeof en, "%s/enable", dev);
        FILE *f = fopen(en, "w");
        if (f) { fputs("1", f); fclose(f); }
        enable_bus_master(dev);
        snprintf(res, sizeof res, "%s/resource0", dev);
    }
    int fd = open(res, O_RDWR | O_SYNC);
    if (fd < 0) { perror(res); return -1; }
    // Gen2 images expose 256 KiB (aa_host + Cra); the Gen3 image has no Cra, so BAR0 is 128 KiB.
    struct stat st;
    size_t bar_len = BAR_SIZE;
    if (fstat(fd, &st) == 0 && st.st_size > 0 && (size_t)st.st_size < bar_len) bar_len = (size_t)st.st_size;
    bar = mmap(NULL, bar_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (bar == MAP_FAILED) { perror("mmap"); return -1; }
    card_id = rd(0);
    if (card_id < 0xAA060001u || card_id > 0xAA060007u) {
        fprintf(stderr, "ERROR: %s reads ID 0x%08x, expected 0xAA060001..7\n", res, card_id);
        return -1;
    }
    return 0;
}

static void print_status(void) {
    uint32_t st   = rd(1);
    uint32_t cfg0 = rd(3), cfg1 = rd(4), cfg2 = rd(5), ext = rd(6);
    int temp_c = (int)((st >> 8) & 0xFF) - 128;
    printf("aa_card ID=0x%08x  NLAYERS=%u UNITS=%u D=%u PK=%u SB=%u VB=%u TMV_D=%u TMV_R=%u\n",
           card_id, cfg0 >> 24, (cfg0 >> 16) & 0xFF, cfg0 & 0xFFFF,
           cfg1 & 0xFFFF, cfg1 >> 24, (cfg1 >> 16) & 0xFF, cfg2 & 0xFFFF, cfg2 >> 16);
    printf("  DDR3: init=%u cal_ok=%u cal_fail=%u  PCIe: L0=%u Gen%u x%u (LTSSM=0x%02x)  DMA=%s  Die: %d C\n",
           (st >> 2) & 1, (st >> 3) & 1, (st >> 4) & 1,
           (st >> 5) & 1, (ext >> 14) & 3, (ext >> 8) & 0xF, ext & 0x1F,
           (card_id >= 0xAA060003u) ? "ENABLED" : "off", temp_c);
}

static int wait_idle(uint32_t mask, double timeout_s) {
    double t0 = now();
    while (rd(1) & mask) {
        if (now() - t0 > timeout_s) return -1;
    }
    return 0;
}

// ---------------------------------------------------------------- Hugepage + pagemap + Cra A2P DMA
typedef struct {
    uint8_t *va;
    int      n_pages;
    uint64_t page_sz;
    uint64_t gpa[MAX_HP];
} dma_pool_t;

static inline int is_v5_1g(void) { return card_id >= 0xAA060004u; }
static inline uint64_t hp_size(void) { return is_v5_1g() ? HP_SIZE_1G : HP_SIZE_2M; }
static inline int hp_max_entries(void) { return is_v5_1g() ? 64 : 512; }

static inline void wr_txs_addr(uint32_t lo_reg, uint32_t hi_reg, uint64_t addr) {
    wr(lo_reg, (uint32_t)(addr & 0xFFFFFFFFULL));
    if (is_v5_1g()) wr(hi_reg, (uint32_t)((addr >> 32) & 0xFu));
}

static int ensure_hugepages(int need, int use_1g) {
    const char *path = use_1g
        ? "/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"
        : "/proc/sys/vm/nr_hugepages";
    FILE *f = fopen(path, "r");
    int cur = 0;
    if (f) { (void)fscanf(f, "%d", &cur); fclose(f); }
    if (cur >= need) return 0;
    f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "%d\n", need);
    fclose(f);
    f = fopen(path, "r");
    int got = 0;
    if (f) { (void)fscanf(f, "%d", &got); fclose(f); }
    return (got >= need) ? 0 : -1;
}

static int dma_alloc_pool(dma_pool_t *p, int n_pages, int a2p_base_entry) {
    memset(p, 0, sizeof *p);
    int use_1g = is_v5_1g();
    uint64_t psz = hp_size();
    int shift = use_1g ? 30 : 21;
    uint64_t a2p_mask = ~(psz - 1ULL);
    if (n_pages <= 0 || a2p_base_entry + n_pages > hp_max_entries()) return -1;
    if (ensure_hugepages(a2p_base_entry + n_pages, use_1g)) {
        fprintf(stderr, "WARN: could not reserve %d x %s hugepages\n",
                a2p_base_entry + n_pages, use_1g ? "1GiB" : "2MiB");
        return -1;
    }
    size_t sz = (size_t)n_pages * (size_t)psz;
    void *va = mmap(NULL, sz, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (shift << MAP_HUGE_SHIFT), -1, 0);
    if (va == MAP_FAILED) {
        perror("mmap(MAP_HUGETLB)");
        return -1;
    }
    if (mlock(va, sz)) perror("mlock (continuing)");
    // Fault every hugepage so Linux assigns real GPAs
    for (int i = 0; i < n_pages; i++) ((volatile uint8_t *)va)[(size_t)i * (size_t)psz] = 0;

    int pm = open("/proc/self/pagemap", O_RDONLY);
    if (pm < 0) { perror("/proc/self/pagemap"); munmap(va, sz); return -1; }

    for (int i = 0; i < n_pages; i++) {
        uintptr_t v = (uintptr_t)va + (size_t)i * (size_t)psz;
        uint64_t entry = 0;
        if (pread(pm, &entry, 8, (off_t)((v >> 12) * 8)) != 8 || !(entry & (1ULL << 63))) {
            fprintf(stderr, "ERROR: pagemap hugepage %d not present (entry=0x%llx)\n",
                    i, (unsigned long long)entry);
            close(pm); munmap(va, sz); return -1;
        }
        uint64_t gpa = (entry & ((1ULL << 55) - 1)) << 12;
        if (gpa & (psz - 1ULL)) {
            fprintf(stderr, "ERROR: hugepage %d GPA 0x%llx not %s aligned!\n",
                    i, (unsigned long long)gpa, use_1g ? "1GiB" : "2MiB");
            close(pm); munmap(va, sz); return -1;
        }
        p->gpa[i] = gpa;
        int e = a2p_base_entry + i;
        if (use_1g) {
            if (gpa >> 40) {
                fprintf(stderr, "ERROR: hugepage %d GPA 0x%llx exceeds 40-bit (1 TiB) Txs reach!\n",
                        i, (unsigned long long)gpa);
                close(pm); munmap(va, sz); return -1;
            }
            // v5 (AVALON_ADDR_WIDTH=64, TX_S_ADDR_WIDTH=40): program aa_host 64x1GiB LUT (0x0026/0x0027)
            wr(0x0026, (uint32_t)e);
            wr(0x0027, (uint32_t)((gpa >> 30) & 0x3FFULL));
        } else {
            uint32_t lo = (uint32_t)(gpa & a2p_mask) | ((gpa >> 32) ? 1u : 0u);
            uint32_t hi = (uint32_t)(gpa >> 32);
            wr(CRA_A2P_W + (uint32_t)e * 2,     lo);
            wr(CRA_A2P_W + (uint32_t)e * 2 + 1, hi);
        }
    }
    close(pm);
    if (!use_1g) {
        // Read back entry 0 to fence and verify Cra A2P write
        uint32_t rb = rd(CRA_A2P_W + (uint32_t)a2p_base_entry * 2);
        uint32_t exp0 = (uint32_t)(p->gpa[0] & a2p_mask) | ((p->gpa[0] >> 32) ? 1u : 0u);
        uint32_t check_mask = (uint32_t)(a2p_mask & 0xFFFFFFFFULL) | 3u;
        if ((rb & check_mask) != exp0) {
            fprintf(stderr, "ERROR: Cra A2P readback mismatch: got 0x%08x exp 0x%08x\n", rb, exp0);
            munmap(va, sz); return -1;
        }
    } else {
        (void)rd(0); // MMIO read fence for PTAB writes
    }
    p->va = (uint8_t *)va;
    p->n_pages = n_pages;
    p->page_sz = psz;
    return 0;
}

static void dma_free_pool(dma_pool_t *p) {
    if (p->va) {
        munmap(p->va, (size_t)p->n_pages * (size_t)p->page_sz);
        p->va = NULL;
    }
}

static int test_ddr3(void) {
    const uint32_t N = 1024;
    uint32_t addrs[N];
    uint32_t x = 0x12345678u;
    double t0 = now();
    for (uint32_t i = 0; i < N; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        addrs[i] = x & 0x03FFFFFFu;
        wr(0x001B, addrs[i]);
        for (uint32_t w = 0; w < 16; w++) {
            uint32_t v = (addrs[i] ^ (w * 0x9E3779B9u)) + i;
            wr(0x3800 + w, v);
        }
    }
    if (wait_idle(2, 2.0)) { fprintf(stderr, "ERROR: DDR3 write timeout\n"); return 1; }
    double tw = now() - t0;
    int errs = 0;
    for (uint32_t i = 0; i < N; i++) {
        wr(0x001B, addrs[i]);
        wr(0x0010, 1u << 4);
        if (wait_idle(2, 2.0)) { fprintf(stderr, "ERROR: DDR3 read timeout at %u\n", i); return 1; }
        for (uint32_t w = 0; w < 16; w++) {
            uint32_t exp = (addrs[i] ^ (w * 0x9E3779B9u)) + i;
            uint32_t got = rd(0x4400 + w);
            if (got != exp) {
                if (errs < 10) fprintf(stderr, "DDR3 FAIL i=%u addr=0x%07x w=%u got=0x%08x exp=0x%08x\n",
                                       i, addrs[i], w, got, exp);
                errs++;
            }
        }
    }
    printf("DDR3 4 GiB random 512b R/W test: %u beats (64 KB), %.2f MB/s wr, %d errors\n",
           N, (N * 64.0) / tw / 1e6, errs);
    return errs ? 1 : 0;
}

static int test_dma(void) {
    if (card_id < 0xAA060003u) {
        fprintf(stderr, "ERROR: card ID 0x%08x does not support DMA (need >= 0xAA060003)\n", card_id);
        return 1;
    }
    dma_pool_t hp;
    if (dma_alloc_pool(&hp, 1, 0)) return 1;
    printf("DMA hugepage[0]: GPA=0x%llx mapped into %s[0] (%s)\n",
           (unsigned long long)hp.gpa[0], is_v5_1g() ? "ptab" : "Cra A2P", is_v5_1g() ? "1GiB" : "2MiB");

    // Fill 2 MiB (32,768 x 512-bit beats) with PRNG pattern and DMA -> DDR3 @ 0x0100000
    uint32_t *buf = (uint32_t *)hp.va;
    const uint32_t BEATS = (uint32_t)(HP_SIZE_2M / 64); // 32768
    for (uint32_t i = 0; i < BEATS * 16; i++) buf[i] = (i * 0x9E3779B9u) ^ 0xA5A55A5Au;
    __sync_synchronize();

    // Benchmark 32 x 2 MiB = 64 MiB Host -> DDR3 DMA!
    double t0 = now();
    for (int rep = 0; rep < 32; rep++) {
        wr(0x001B, 0x0100000u);            // DDR_PTR
        wr_txs_addr(0x001C, 0x0022, 0ULL); // DMA_TXS_ADDR = 0
        wr(0x001D, BEATS);                 // 32768 x 64B = 2 MiB
        wr(0x0010, 1u << 6);               // dma_h2d_go
        if (wait_idle(1u << 6, 5.0)) {
            fprintf(stderr, "ERROR: DMA H2D timeout at rep=%d (STATUS=0x%08x)\n", rep, rd(1));
            dma_free_pool(&hp); return 1;
        }
    }
    double dt = now() - t0;
    double mb = 32.0 * (double)HP_SIZE_2M / 1e6;

    // Spot-check 256 beats across the 2 MiB DDR3 region via PIO readback
    int errs = 0;
    for (uint32_t b = 0; b < BEATS; b += 128) {
        wr(0x001B, 0x0100000u + b);
        wr(0x0010, 1u << 4);
        if (wait_idle(2, 2.0)) { fprintf(stderr, "ERROR: DDR3 readback timeout\n"); dma_free_pool(&hp); return 1; }
        for (uint32_t w = 0; w < 16; w++) {
            uint32_t got = rd(0x4400 + w);
            uint32_t exp = buf[b * 16 + w];
            if (got != exp) {
                if (errs < 10) fprintf(stderr, "DMA FAIL b=%u w=%u got=0x%08x exp=0x%08x\n", b, w, got, exp);
                errs++;
            }
        }
    }
    printf("PCIe Bus-Master DMA H2D test: %.1f MB in %.3f s = %.1f MB/s, %d errors! (DMA_SEQ=%u)\n",
           mb, dt, mb / dt, errs, rd(9));
    dma_free_pool(&hp);
    return errs ? 1 : 0;
}

static int load_static(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    uint32_t hdr[2];
    size_t cap = 65536;
    uint32_t *buf = malloc(cap * sizeof(uint32_t));
    uint64_t total_w = 0;
    double t0 = now();
    while (fread(hdr, 4, 2, f) == 2) {
        if (hdr[0] == 0xFFFFFFFFu) break;
        uint32_t alt = hdr[0] >> 31;
        uint32_t addr = hdr[0] & 0x7FFFFFFFu;
        uint32_t cnt = hdr[1];
        if (cnt > cap) {
            cap = cnt;
            buf = realloc(buf, cap * sizeof(uint32_t));
        }
        if (fread(buf, 4, cnt, f) != cnt) { fprintf(stderr, "ERROR: short static.bin\n"); fclose(f); free(buf); return -1; }
        if (!alt) {
            for (uint32_t i = 0; i < cnt; i++) wr(addr, buf[i]);
        } else {
            for (uint32_t i = 0; i < cnt; i++) wr(addr + (i & 1u), buf[i]);
        }
        total_w += cnt;
    }
    rd(0);
    double dt = now() - t0;
    printf("Loaded static weights/LUTs: %llu words (%.2f MB) in %.2f s (%.1f MB/s)\n",
           (unsigned long long)total_w, total_w * 4.0 / 1e6, dt, total_w * 4.0 / dt / 1e6);
    free(buf);
    fclose(f);
    return 0;
}

// ---------------------------------------------------------------- young neurons (v6, ID >= 0xAA06_0006)
// Registers: 0x0029 YOUNG_EN ([NL-1:0] layer mask, [31] trace_en), 0x002A base, 0x002B per-layer
// stride, 0x002C trace base, 0x002D theta_q, 0x002E inv1mt_q, 0x002F YMU_PTR (auto-inc), 0x4C00 YMU data.
// All DDR3 word addresses must sit below DDR_HOT_LIMIT. Call only while the engine is idle.
static inline int has_young(void) { return card_id >= 0xAA060006u; }
static inline int has_d2h(void)   { return card_id >= 0xAA060007u; }

static int ddr_pio_write(uint32_t addr, const uint32_t w[16]) {
    wr(0x001B, addr);
    for (uint32_t j = 0; j < 16; j++) wr(0x3800 + j, w[j]);
    return 0;
}

static int ddr_pio_read(uint32_t addr, uint32_t w[16]) {
    wr(0x001B, addr);
    wr(0x0010, 1u << 4);
    if (wait_idle(2, 1.0)) return -1;
    for (uint32_t j = 0; j < 16; j++) w[j] = rd(0x4400 + j);
    return 0;
}

// mu file: int32 little-endian, nlayers*D values (layer-major), from aa/young_card.py.
static int young_load_mu(const char *path) {
    uint32_t d = rd(3) & 0xFFFF, nl = rd(3) >> 24;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int32_t *mu = malloc((size_t)nl * d * 4);
    size_t got = fread(mu, 4, (size_t)nl * d, f);
    fclose(f);
    if (got != (size_t)nl * d) { free(mu); return -2; }
    wr(0x002F, 0);
    for (size_t i = 0; i < (size_t)nl * d; i++) wr(0x4C00 + (uint32_t)(i & 0x3FF), (uint32_t)mu[i]);
    free(mu);
    return 0;
}

// write file: records of {u32 addr, u32 beat[16]} (bucket beats, key beats, value rows).
static long young_write_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t r[17];
    long n = 0;
    while (fread(r, 4, 17, f) == 17) { ddr_pio_write(r[0], r + 1); n++; }
    fclose(f);
    if (wait_idle(2, 2.0)) return -2;
    return n;
}

// zero n beats from addr (bucket table reset after sleep).
static long young_zero_pio(uint32_t addr, uint32_t n) {
    static const uint32_t z[16] = {0};
    for (uint32_t i = 0; i < n; i++) ddr_pio_write(addr + i, z);
    return wait_idle(2, 10.0) ? -2 : (long)n;
}

#define DMA_ZERO_OFF   (2ULL << 20)    // 2 MiB zeroed slab inside daemon's 1 GiB hugepage
#define DMA_ZERO_BEATS (32768u)        // 2 MiB / 64 B per 512-bit beat
#define DMA_TRACE_OFF  (4ULL << 20)    // 64 KiB/card trace landing area inside daemon's 1 GiB hugepage
#define DMA_TRACE_SLOT (65536ULL)      // 1024 x 512b beats per card (fits 32 layers x 32 beat stride)

static long young_zero_dma(uint32_t addr, uint32_t n, int dma_zero_ok) {
    if (!dma_zero_ok || n < 64) return young_zero_pio(addr, n);
    uint32_t cur = addr, rem = n;
    while (rem >= 64) {
        uint32_t chunk = rem > DMA_ZERO_BEATS ? DMA_ZERO_BEATS : rem;
        wr(0x001B, cur);
        wr_txs_addr(0x001C, 0x0022, DMA_ZERO_OFF);
        wr(0x001D, chunk);
        wr(0x0010, 1u << 6); // dma_h2d_go
        if (wait_idle(1u << 6, 5.0)) return -2;
        cur += chunk;
        rem -= chunk;
    }
    if (rem > 0) {
        if (young_zero_pio(cur, rem) < 0) return -2;
    }
    return (long)n;
}

static inline float dot_i8_f32(const int8_t *w, const float *x, uint32_t d) {
#ifdef __AVX2__
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t j = 0;
    for (; j + 16 <= d; j += 16) {
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + j))));
        __m256 x0 = _mm256_loadu_ps(x + j);
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + j + 8))));
        __m256 x1 = _mm256_loadu_ps(x + j + 8);
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 t = _mm_add_ps(lo, hi);
    t = _mm_hadd_ps(t, t);
    t = _mm_hadd_ps(t, t);
    float res = _mm_cvtss_f32(t);
    for (; j < d; j++) res += (float)w[j] * x[j];
    return res;
#else
    float res = 0.0f;
    for (uint32_t j = 0; j < d; j++) res += (float)w[j] * x[j];
    return res;
#endif
}

static inline void axpy_i8_f32(float *dst, float a, const int8_t *w, uint32_t d) {
#ifdef __AVX2__
    __m256 va = _mm256_set1_ps(a);
    uint32_t j = 0;
    for (; j + 16 <= d; j += 16) {
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + j))));
        __m256 d0 = _mm256_loadu_ps(dst + j);
        _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(va, w0, d0));
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + j + 8))));
        __m256 d1 = _mm256_loadu_ps(dst + j + 8);
        _mm256_storeu_ps(dst + j + 8, _mm256_fmadd_ps(va, w1, d1));
    }
    for (; j < d; j++) dst[j] += a * (float)w[j];
#else
    for (uint32_t j = 0; j < d; j++) dst[j] += a * (float)w[j];
#endif
}

/* Exact float32 equivalent of aa/young_host.py:head_err using L3-resident int8 emb_w + w_scale. */
static uint32_t compute_head_err(const int32_t *xbuf, const int32_t *norm_f,
                                 const int8_t *emb_w, const float *w_scale,
                                 uint32_t vsz, uint32_t d, int target,
                                 float *logits_buf, float *err_out) {
    float x[4096], nw[4096], n[4096];
    double s2 = 0.0;
    for (uint32_t j = 0; j < d; j++) {
        float v = (float)xbuf[j] * (1.0f / 65536.0f);
        x[j] = v;
        nw[j] = (float)norm_f[j] * (1.0f / 4096.0f);
        s2 += (double)v * (double)v;
    }
    float r = 1.0f / sqrtf((float)(s2 / (double)d) + 1e-6f);
    for (uint32_t j = 0; j < d; j++) n[j] = x[j] * r * nw[j];

    float lmax = -1e30f;
    int argmax = 0;
    #pragma omp parallel
    {
        float loc_max = -1e30f;
        int loc_arg = 0;
        #pragma omp for schedule(static)
        for (uint32_t v = 0; v < vsz; v++) {
            float lv = dot_i8_f32(emb_w + (size_t)v * d, n, d) * w_scale[v];
            logits_buf[v] = lv;
            if (lv > loc_max || (lv == loc_max && (int)v < loc_arg)) {
                loc_max = lv;
                loc_arg = (int)v;
            }
        }
        #pragma omp critical
        {
            if (loc_max > lmax || (loc_max == lmax && loc_arg < argmax)) {
                lmax = loc_max;
                argmax = loc_arg;
            }
        }
    }

    double sum_e = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:sum_e)
    for (uint32_t v = 0; v < vsz; v++) {
        float ev = expf(logits_buf[v] - lmax);
        logits_buf[v] = ev;
        sum_e += (double)ev;
    }
    float inv_sum = 1.0f / (float)sum_e;

    float gw[4096];
    for (uint32_t j = 0; j < d; j++) gw[j] = 0.0f;
    #pragma omp parallel
    {
        float lgw[4096];
        for (uint32_t j = 0; j < d; j++) lgw[j] = 0.0f;
        #pragma omp for schedule(static)
        for (uint32_t v = 0; v < vsz; v++) {
            float pv = logits_buf[v] * inv_sum;
            if ((int)v == target) pv -= 1.0f;
            float a = pv * w_scale[v];
            axpy_i8_f32(lgw, a, emb_w + (size_t)v * d, d);
        }
        #pragma omp critical
        {
            for (uint32_t j = 0; j < d; j++) gw[j] += lgw[j];
        }
    }

    double dot = 0.0;
    for (uint32_t j = 0; j < d; j++) {
        gw[j] *= nw[j];
        dot += (double)gw[j] * (double)x[j];
    }
    float coef = (r * r * r / (float)d) * (float)dot;
    for (uint32_t j = 0; j < d; j++) err_out[j] = r * gw[j] - coef * x[j];
    return (uint32_t)(argmax != target);
}

static int load_experts(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    uint32_t hdr[4];
    if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0xAA455850u) {
        fprintf(stderr, "ERROR: bad experts header in %s\n", path);
        fclose(f); return -1;
    }
    uint32_t burst_b = hdr[1], n_slots = hdr[2], stride = hdr[3];
    wr(0x0012, 0);
    wr(0x0013, stride);
    if (card_id >= 0xAA060003u) wr(0x0020, 0x03FFFFFFu); // default: 100% DDR3

    // Fast Bus-Master DMA path for large contiguous tables (experts_full.bin)
    uint32_t slot_stride_w = 1u;
    while (slot_stride_w < burst_b) slot_stride_w <<= 1; // e.g. 5 -> 8 words (512B/slot)

    // Two 2 MiB staging halves (one 1 GiB page on v5+, two 2 MiB pages on v4): the CPU repacks
    // chunk k+1 into one half while the card DMAs chunk k out of the other.
    dma_pool_t hp = {0};
    int use_dma = (card_id >= 0xAA060003u && n_slots >= 4096 &&
                   dma_alloc_pool(&hp, is_v5_1g() ? 1 : 2, 0) == 0);
    int dma_busy = 0;
    uint64_t dma_busy_slot = 0;

    uint32_t rec_u32 = 1 + burst_b * 16;
    const uint32_t CHUNK = 4096; // 4096 slots x 512B = exact 2 MiB hugepage!
    uint32_t *buf = malloc((size_t)CHUNK * rec_u32 * 4);
    double t0 = now();
    uint64_t done = 0;
    int used_dma = 0;
    uint64_t used_dma_chunks = 0;

    while (done < n_slots) {
        uint32_t n = (n_slots - done > CHUNK) ? CHUNK : (uint32_t)(n_slots - done);
        if (fread(buf, 4, (size_t)n * rec_u32, f) != (size_t)n * rec_u32) {
            fprintf(stderr, "ERROR: short experts file at slot %llu\n", (unsigned long long)done);
            free(buf); dma_free_pool(&hp); fclose(f); return -1;
        }
        // Check if this chunk is strictly contiguous at slot_stride_w
        int contig = use_dma && (n * slot_stride_w * 64ULL <= HP_SIZE_2M);
        uint32_t base_a = buf[0];
        if (contig) {
            for (uint32_t i = 1; i < n; i++) {
                if (buf[(size_t)i * rec_u32] != base_a + i * slot_stride_w) { contig = 0; break; }
            }
        }
        if (contig) {
            used_dma = 1;
            uint64_t off = (uint64_t)(used_dma_chunks++ & 1) * HP_SIZE_2M;
            uint8_t *dst = hp.va + off;
            // Padding between slots stays zero: fresh hugepages are zeroed and only slot data
            // is ever written, always at the same in-half positions.
            for (uint32_t i = 0; i < n; i++) {
                const uint32_t *src = buf + (size_t)i * rec_u32 + 1;
                memcpy(dst + (size_t)i * slot_stride_w * 64, src, (size_t)burst_b * 64);
            }
            if (dma_busy && wait_idle(1u << 6, 5.0)) {
                fprintf(stderr, "ERROR: DMA expert load timeout at slot %llu\n", (unsigned long long)dma_busy_slot);
                free(buf); dma_free_pool(&hp); fclose(f); return -1;
            }
            __sync_synchronize();
            wr(0x001B, base_a);
            wr_txs_addr(0x001C, 0x0022, off);
            wr(0x001D, n * slot_stride_w);
            wr(0x0010, 1u << 6); // dma_h2d_go, left running while the next chunk is read and packed
            dma_busy = 1;
            dma_busy_slot = done;
        } else {
            if (dma_busy && wait_idle(1u << 6, 5.0)) {
                fprintf(stderr, "ERROR: DMA expert load timeout at slot %llu\n", (unsigned long long)dma_busy_slot);
                free(buf); dma_free_pool(&hp); fclose(f); return -1;
            }
            dma_busy = 0;
            for (uint32_t i = 0; i < n; i++) {
                const uint32_t *r = buf + (size_t)i * rec_u32;
                wr(0x001B, r[0]);
                const uint32_t *p = r + 1;
                for (uint32_t b = 0; b < burst_b; b++, p += 16)
                    for (uint32_t w = 0; w < 16; w++) wr(0x3800 + w, p[w]);
            }
        }
        done += n;
    }
    if (dma_busy && wait_idle(1u << 6, 5.0)) {
        fprintf(stderr, "ERROR: DMA expert load timeout at slot %llu\n", (unsigned long long)dma_busy_slot);
        free(buf); dma_free_pool(&hp); fclose(f); return -1;
    }
    if (wait_idle(2, 2.0)) { fprintf(stderr, "ERROR: DDR3 flush timeout\n"); free(buf); dma_free_pool(&hp); fclose(f); return -1; }
    double dt = now() - t0;
    double mb = n_slots * (double)burst_b * 64.0 / 1e6;
    printf("Loaded DDR3 experts (%s via %s): %u slots (%.2f MB) in %.3f s (%.1f MB/s)\n",
           path, used_dma ? "PCIe-DMA" : "PIO", n_slots, mb, dt, mb / dt);
    free(buf);
    dma_free_pool(&hp);
    fclose(f);
    return 0;
}

static int run_verify_impl(const char *dir, int hot_layers) {
    const double afi = afi_mhz();
    char p_stat[512], p_slots[512], p_toks[512];
    snprintf(p_stat,  sizeof p_stat,  "%s/static.bin",       dir);
    snprintf(p_slots, sizeof p_slots, "%s/verify_slots.bin", dir);
    snprintf(p_toks,  sizeof p_toks,  "%s/verify_toks.bin",  dir);
    if (load_static(p_stat)) return 1;

    int hybrid = (hot_layers >= 0);
    dma_pool_t hp_ctrl = {0}, hp_cold = {0};
    int use_dma_tok = 0;

    if (hybrid) {
        if (card_id < 0xAA060003u) {
            fprintf(stderr, "ERROR: verify-hybrid requires card ID >= 0xAA060003\n");
            return 1;
        }
        FILE *f = fopen(p_slots, "rb");
        if (!f) { perror(p_slots); return 1; }
        uint32_t hdr[4];
        if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0xAA455850u) {
            fprintf(stderr, "ERROR: bad experts header\n"); fclose(f); return 1;
        }
        uint32_t burst_b = hdr[1], n_slots = hdr[2], stride = hdr[3];
        uint32_t nlayers = rd(3) >> 24;
        if ((uint32_t)hot_layers > nlayers) hot_layers = (int)nlayers;
        uint32_t hot_limit = (uint32_t)hot_layers * stride;
        uint32_t cold_layers = nlayers - (uint32_t)hot_layers;
        uint64_t psz = hp_size();
        int cold_pages = (int)(((uint64_t)cold_layers * stride * 64ULL + psz - 1) / psz);
        if (cold_pages < 1) cold_pages = 1;

        if (dma_alloc_pool(&hp_ctrl, 1, 0)) { fclose(f); return 1; }
        if (dma_alloc_pool(&hp_cold, cold_pages, 1)) { dma_free_pool(&hp_ctrl); fclose(f); return 1; }
        use_dma_tok = 1;

        wr(0x0012, 0);
        wr(0x0013, stride);
        wr(0x0020, hot_limit);               // DDR_HOT_LIMIT
        wr_txs_addr(0x0021, 0x0025, psz);    // COLD_TXS_BASE = page 1 (2 MiB on v4, 1 GiB on v5)

        uint32_t rec_u32 = 1 + burst_b * 16;
        uint32_t *rec = malloc(rec_u32 * 4);
        uint32_t n_hot = 0, n_cold = 0;
        for (uint32_t i = 0; i < n_slots; i++) {
            if (fread(rec, 4, rec_u32, f) != rec_u32) {
                fprintf(stderr, "ERROR: short verify_slots.bin\n");
                free(rec); fclose(f); dma_free_pool(&hp_cold); dma_free_pool(&hp_ctrl); return 1;
            }
            uint32_t addr = rec[0];
            if (addr < hot_limit) {
                // Place hot slot in on-card DDR3
                wr(0x001B, addr);
                const uint32_t *p = rec + 1;
                for (uint32_t b = 0; b < burst_b; b++, p += 16)
                    for (uint32_t w = 0; w < 16; w++) wr(0x3800 + w, p[w]);
                n_hot++;
            } else {
                // Place cold slot on the FPGA host Host RAM hugepages!
                uint64_t off_bytes = (uint64_t)(addr - hot_limit) * 64ULL;
                memcpy(hp_cold.va + off_bytes, rec + 1, (size_t)burst_b * 64);
                n_cold++;
            }
        }
        free(rec);
        fclose(f);
        __sync_synchronize();
        if (wait_idle(2, 2.0)) return 1;
        printf("HYBRID SPLIT: hot_layers=0..%d (%u slots in DDR3), cold_layers=%d..%u (%u slots in %d x %s Host RAM hugepages!)\n",
               hot_layers - 1, n_hot, hot_layers, nlayers - 1, n_cold, cold_pages, is_v5_1g() ? "1GiB" : "2MiB");
    } else {
        if (load_experts(p_slots)) return 1;
        if (card_id >= 0xAA060003u && dma_alloc_pool(&hp_ctrl, 1, 0) == 0)
            use_dma_tok = 1;
    }

    FILE *f = fopen(p_toks, "rb");
    if (!f) { perror(p_toks); return 1; }
    uint32_t hdr[3];
    if (fread(hdr, 4, 3, f) != 3 || hdr[0] != 0xAA544F4Bu) {
        fprintf(stderr, "ERROR: bad verify_toks.bin\n"); fclose(f); return 1;
    }
    uint32_t ntok = hdr[1], d = hdr[2];
    int32_t *xin  = malloc((size_t)ntok * d * 4);
    int32_t *xout = malloc((size_t)ntok * d * 4);
    if (fread(xin,  4, (size_t)ntok * d, f) != (size_t)ntok * d ||
        fread(xout, 4, (size_t)ntok * d, f) != (size_t)ntok * d) {
        fprintf(stderr, "ERROR: short verify_toks.bin\n"); fclose(f); return 1;
    }
    fclose(f);

    if (use_dma_tok) {
        wr_txs_addr(0x001E, 0x0023, 0x0000ULL); // DMA_XIN_ADDR
        wr_txs_addr(0x001F, 0x0024, 0x1000ULL); // DMA_XOUT_ADDR
    }

    wr(0x0010, 1u << 1); // state_clr
    if (wait_idle(1, 2.0)) { fprintf(stderr, "ERROR: state_clr timeout\n"); return 1; }

    int errs = 0;
    uint64_t tot_cyc = 0, tot_hot = 0, tot_cold = 0;
    uint32_t exp_seq = (card_id >= 0xAA060003u) ? rd(9) : 0;
    volatile int32_t  *dma_xin  = use_dma_tok ? (volatile int32_t  *)(hp_ctrl.va + 0x0000) : NULL;
    volatile int32_t  *dma_xout = use_dma_tok ? (volatile int32_t  *)(hp_ctrl.va + 0x1000) : NULL;
    volatile uint32_t *dma_ftr  = use_dma_tok ? (volatile uint32_t *)(hp_ctrl.va + 0x1000 + d * 4) : NULL;
    if (use_dma_tok) dma_ftr[0] = 0;

    double t0 = now();
    for (uint32_t t = 0; t < ntok; t++) {
        uint32_t cyc = 0, hbeats = 0, cbeats = 0;
        int terr = 0;
        if (use_dma_tok) {
            exp_seq++;
            for (uint32_t j = 0; j < d; j++) dma_xin[j] = xin[t * d + j];
            __sync_synchronize();
            wr(0x0010, 1u << 7); // dma_tok_go
            double tw0 = now();
            while (dma_ftr[0] != exp_seq) {
                #ifdef __AVX2__
                _mm_pause();
                #endif
                if (now() - tw0 > 5.0) {
                    fprintf(stderr, "ERROR: DMA tok %u timeout (ftr[0]=%u exp=%u STATUS=0x%08x SEQ=%u)\n",
                            t, dma_ftr[0], exp_seq, rd(1), rd(9));
                    dma_free_pool(&hp_cold); dma_free_pool(&hp_ctrl); free(xin); free(xout); return 1;
                }
            }
            __sync_synchronize();
            cyc    = dma_ftr[1];
            hbeats = dma_ftr[2];
            cbeats = dma_ftr[3];
            for (uint32_t j = 0; j < d; j++) {
                int32_t got = dma_xout[j];
                int32_t exp = xout[t * d + j];
                if (got != exp) {
                    if (errs < 16) fprintf(stderr, "FAIL tok %u j=%u: got %d exp %d\n", t, j, got, exp);
                    errs++; terr++;
                }
            }
        } else {
            for (uint32_t j = 0; j < d; j++) wr(0x4000 + j, (uint32_t)xin[t * d + j]);
            wr(0x0010, 1u << 0);
            if (wait_idle(1, 2.0)) { fprintf(stderr, "ERROR: tok %u timeout\n", t); return 1; }
            cyc    = rd(2);
            hbeats = rd(7);
            for (uint32_t j = 0; j < d; j++) {
                int32_t got = (int32_t)rd(0x4000 + j);
                int32_t exp = xout[t * d + j];
                if (got != exp) {
                    if (errs < 16) fprintf(stderr, "FAIL tok %u j=%u: got %d exp %d\n", t, j, got, exp);
                    errs++; terr++;
                }
            }
        }
        tot_cyc += cyc; tot_hot += hbeats; tot_cold += cbeats;
        printf("  tok %2u: %6u cyc (%.1f us @ %.3f MHz), hot_ddr=%4u cold_pcie=%4u beats, %d mismatches\n",
               t, cyc, cyc / afi, afi, hbeats, cbeats, terr);
    }
    double wall = now() - t0;
    double avg_cyc = (double)tot_cyc / ntok;
    int temp_c = (int)((rd(1) >> 8) & 0xFF) - 128;
    printf("%s: %u tokens x 6 layers (%s), %d total mismatches (hot=%llu cold=%llu beats)\n",
           errs ? "FAIL" : "PASS", ntok, use_dma_tok ? (hybrid ? "HYBRID-DMA" : "DMA") : "PIO",
           errs, (unsigned long long)tot_hot, (unsigned long long)tot_cold);
    printf("  FPGA engine: %.1f cyc/tok = %.2f us/tok = %.1f tok/s  (end-to-end: %.1f tok/s)  Die: %d C\n",
           avg_cyc, avg_cyc / afi, (afi * 1e6) / avg_cyc, ntok / wall, temp_c);
    dma_free_pool(&hp_cold);
    dma_free_pool(&hp_ctrl);
    free(xin); free(xout);
    return errs ? 1 : 0;
}

static int run_serve(void) {
    uint32_t d = rd(3) & 0xFFFF;
    uint32_t cmd;
    int32_t *buf = malloc(d * 4);
    while (fread(&cmd, 4, 1, stdin) == 1) {
        if (cmd == 0) {
            wr(0x0010, 1u << 1);
            if (wait_idle(1, 2.0)) return 1;
            uint32_t ok = 0;
            fwrite(&ok, 4, 1, stdout);
            fflush(stdout);
        } else if (cmd == 1) {
            if (fread(buf, 4, d, stdin) != d) break;
            for (uint32_t j = 0; j < d; j++) wr(0x4000 + j, (uint32_t)buf[j]);
            wr(0x0010, 1u << 0);
            if (wait_idle(1, 2.0)) return 1;
            uint32_t meta[3] = { rd(2), rd(7), rd(1) };
            for (uint32_t j = 0; j < d; j++) buf[j] = (int32_t)rd(0x4000 + j);
            fwrite(meta, 4, 3, stdout);
            fwrite(buf, 4, d, stdout);
            fflush(stdout);
        } else {
            break;
        }
    }
    free(buf);
    return 0;
}

static inline int32_t dot_i8_i16(const int8_t *w, const int16_t *x, uint32_t d) {
#ifdef __AVX2__
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    uint32_t j = 0;
    for (; j + 32 <= d; j += 32) {
        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + j)));
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + j));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
        __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + j + 16)));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + j + 16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w1, x1));
    }
    __m256i sum = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm256_castsi256_si128(sum);
    __m128i hi = _mm256_extracti128_si256(sum, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    int32_t res = _mm_cvtsi128_si32(s);
    for (; j < d; j++) res += (int32_t)w[j] * (int32_t)x[j];
    return res;
#else
    int32_t res = 0;
    for (uint32_t j = 0; j < d; j++) res += (int32_t)w[j] * (int32_t)x[j];
    return res;
#endif
}

static inline int32_t rsr64(int64_t v, int s) {
    if (s <= 0) return (int32_t)(v << (-s));
    return (int32_t)((v + (1LL << (s - 1))) >> s);
}

static int run_gen_core(const char *dir, int n_gen, float temp, const char *ids_csv,
                        dma_pool_t *ext_hp, int use_ext_hp) {
    const double afi = afi_mhz();
    char p_emb[512];
    snprintf(p_emb, sizeof p_emb, "%s/emb_head.bin", dir);
    FILE *f = fopen(p_emb, "rb");
    if (!f) { perror(p_emb); return 1; }
    uint32_t hdr[3];
    if (fread(hdr, 4, 3, f) != 3 || hdr[0] != 0xAA454D42u) {
        fprintf(stderr, "ERROR: bad emb_head.bin\n"); fclose(f); return 1;
    }
    uint32_t vsz = hdr[1], d = hdr[2];
    int32_t *norm_f   = malloc(d * 4);
    int8_t  *emb_w    = aligned_alloc(32, ((size_t)vsz * d + 31) & ~31ULL);
    float   *w_scale  = malloc(vsz * 4);
    int32_t *emb_mant = malloc(vsz * 4);
    int32_t *emb_sh   = malloc(vsz * 4);
    if (fread(norm_f,   4, d, f) != d ||
        fread(emb_w,    1, (size_t)vsz * d, f) != (size_t)vsz * d ||
        fread(w_scale,  4, vsz, f) != vsz ||
        fread(emb_mant, 4, vsz, f) != vsz ||
        fread(emb_sh,   4, vsz, f) != vsz) {
        fprintf(stderr, "ERROR: short emb_head.bin\n"); fclose(f); return 1;
    }
    fclose(f);

    int prompt[2048], n_prompt = 0;
    const char *p = ids_csv;
    while (*p && n_prompt < 2048) {
        char *e;
        long v = strtol(p, &e, 10);
        if (e == p) break;
        prompt[n_prompt++] = (int)v;
        p = (*e == ',') ? e + 1 : e;
    }
    if (n_prompt == 0) { fprintf(stderr, "ERROR: empty prompt IDs\n"); return 1; }

    dma_pool_t own_hp = {0};
    dma_pool_t *hp = use_ext_hp ? ext_hp : &own_hp;
    int use_dma = use_ext_hp || (card_id >= 0xAA060003u && dma_alloc_pool(&own_hp, 1, 0) == 0);
    if (use_dma) {
        wr_txs_addr(0x001E, 0x0023, 0x0000ULL);
        wr_txs_addr(0x001F, 0x0024, 0x1000ULL);
    }

    int32_t *xbuf = malloc(d * 4);
    float   *xf   = malloc(d * 4);
    int16_t *xq   = aligned_alloc(32, ((size_t)d * 2 + 31) & ~31ULL);
    float   *logits = malloc(vsz * 4);
    int     *out_ids = malloc((size_t)n_gen * 4);

    wr(0x0010, 1u << 1);
    if (wait_idle(1, 2.0)) { fprintf(stderr, "ERROR: state_clr timeout\n"); return 1; }

    volatile int32_t  *dma_xin  = use_dma ? (volatile int32_t  *)(hp->va + 0x0000) : NULL;
    volatile int32_t  *dma_xout = use_dma ? (volatile int32_t  *)(hp->va + 0x1000) : NULL;
    volatile uint32_t *dma_ftr  = use_dma ? (volatile uint32_t *)(hp->va + 0x1000 + d * 4) : NULL;
    uint32_t exp_seq = use_dma ? rd(9) : 0;
    if (use_dma) dma_ftr[0] = 0;

    uint64_t tot_cyc = 0, tot_hot = 0, tot_cold = 0;
    double t_fpga = 0.0, t_io = 0.0, t_head = 0.0;
    uint32_t rng = (uint32_t)time(NULL) ^ 0x9E3779B9u;
    double t0 = now();

    int total_steps = n_prompt + n_gen;
    int cur_tok = prompt[0];
    for (int step = 0; step < total_steps; step++) {
        double ta = now();
        const int8_t *ew = emb_w + (size_t)cur_tok * d;
        int64_t em = emb_mant[cur_tok];
        int es = emb_sh[cur_tok] - 16;

        if (use_dma) {
            exp_seq++;
            for (uint32_t j = 0; j < d; j++)
                dma_xin[j] = rsr64((int64_t)ew[j] * em, es);
            __sync_synchronize();
            double tb = now();
            wr(0x0010, 1u << 7); // ONE posted MMIO write!
            while (dma_ftr[0] != exp_seq) {
                #ifdef __AVX2__
                _mm_pause();
                #endif
            }
            __sync_synchronize();
            double tc = now();
            tot_cyc  += dma_ftr[1];
            tot_hot  += dma_ftr[2];
            tot_cold += dma_ftr[3];
            for (uint32_t j = 0; j < d; j++) xbuf[j] = dma_xout[j];
            double td = now();
            t_io   += (tb - ta) + (td - tc);
            t_fpga += (tc - tb);
        } else {
            for (uint32_t j = 0; j < d; j++)
                wr(0x4000 + j, (uint32_t)rsr64((int64_t)ew[j] * em, es));
            double tb = now();
            wr(0x0010, 1u << 0);
            if (wait_idle(1, 2.0)) { fprintf(stderr, "ERROR: tok timeout\n"); return 1; }
            double tc = now();
            tot_cyc += rd(2);
            tot_hot += rd(7);
            if (card_id >= 0xAA060002u) {
                for (uint32_t k = 0; k < d / 2; k++) {
                    uint32_t pk = rd(0x4800 + k);
                    xbuf[2 * k]     = ((int32_t)(int16_t)(pk & 0xFFFFu)) << 6;
                    xbuf[2 * k + 1] = ((int32_t)(int16_t)(pk >> 16))     << 6;
                }
            } else {
                for (uint32_t j = 0; j < d; j++) xbuf[j] = (int32_t)rd(0x4000 + j);
            }
            double td = now();
            t_io   += (tb - ta) + (td - tc);
            t_fpga += (tc - tb);
        }

        if (step + 1 < n_prompt) { cur_tok = prompt[step + 1]; continue; }
        if (step == total_steps - 1) break;

        double th0 = now();
        double s2 = 0.0;
        for (uint32_t j = 0; j < d; j++) {
            float v = (float)xbuf[j] * (1.0f / 65536.0f);
            xf[j] = v;
            s2 += (double)v * (double)v;
        }
        float inv_rms = 1.0f / sqrtf((float)(s2 / d) + 1e-6f);
        float max_a = 1e-12f;
        for (uint32_t j = 0; j < d; j++) {
            float v = xf[j] * inv_rms * ((float)norm_f[j] * (1.0f / 4096.0f));
            xf[j] = v;
            float a = fabsf(v);
            if (a > max_a) max_a = a;
        }
        float qscale = 16384.0f / max_a;
        float inv_q  = max_a / 16384.0f;
        for (uint32_t j = 0; j < d; j++) xq[j] = (int16_t)lrintf(xf[j] * qscale);

        int best_id = 0;
        float best_val = -1e30f;
        enum { TOPK = 64 };
        int   tk_id[TOPK];
        float tk_val[TOPK];
        int   tk_n = 0;

        #pragma omp parallel
        {
            int   l_id[TOPK];
            float l_val[TOPK];
            int   l_n = 0;
            float l_min = -1e30f;
            int   l_min_idx = 0;

            #pragma omp for schedule(static)
            for (uint32_t v = 0; v < vsz; v++) {
                float s = (float)dot_i8_i16(emb_w + (size_t)v * d, xq, d) * (w_scale[v] * inv_q);
                if (l_n < TOPK) {
                    l_id[l_n] = (int)v; l_val[l_n] = s;
                    if (l_n == 0 || s < l_min) { l_min = s; l_min_idx = l_n; }
                    l_n++;
                } else if (s > l_min) {
                    l_id[l_min_idx] = (int)v; l_val[l_min_idx] = s;
                    l_min = l_val[0]; l_min_idx = 0;
                    for (int k = 1; k < TOPK; k++)
                        if (l_val[k] < l_min) { l_min = l_val[k]; l_min_idx = k; }
                }
            }
            #pragma omp critical
            {
                for (int i = 0; i < l_n; i++) {
                    if (l_val[i] > best_val) { best_val = l_val[i]; best_id = l_id[i]; }
                    if (tk_n < TOPK) {
                        tk_id[tk_n] = l_id[i]; tk_val[tk_n] = l_val[i]; tk_n++;
                    } else {
                        int mi = 0;
                        for (int k = 1; k < TOPK; k++) if (tk_val[k] < tk_val[mi]) mi = k;
                        if (l_val[i] > tk_val[mi]) { tk_id[mi] = l_id[i]; tk_val[mi] = l_val[i]; }
                    }
                }
            }
        }

        int nxt = best_id;
        if (temp > 0.0f && tk_n > 0) {
            double sum_e = 0.0;
            float probs[TOPK];
            float inv_t = 1.0f / temp;
            for (int k = 0; k < tk_n; k++) {
                float z = (tk_val[k] - best_val) * inv_t;
                float p_v = (z > -20.0f) ? expf(z) : 0.0f;
                probs[k] = p_v;
                sum_e += p_v;
            }
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            double r = ((double)(rng & 0xFFFFFFu) / (double)0x1000000u) * sum_e;
            double acc = 0.0;
            nxt = best_id;
            for (int k = 0; k < tk_n; k++) {
                acc += probs[k];
                if (acc >= r) { nxt = tk_id[k]; break; }
            }
        }
        t_head += now() - th0;
        out_ids[step - n_prompt + 1] = nxt;
        cur_tok = nxt;
    }

    double wall = now() - t0;
    int temp_c = (int)((rd(1) >> 8) & 0xFF) - 128;
    int gen_cnt = n_gen - 1;
    printf("IDS:");
    for (int i = 0; i < gen_cnt; i++) printf("%s%d", i ? "," : "", out_ids[i]);
    printf("\n");
    printf("GEN BENCH (%d prompt + %d gen = %d FPGA steps, transport=%s, hot=%llu cold=%llu beats):\n",
           n_prompt, gen_cnt, total_steps, use_dma ? "PCIe-DMA" : "PIO",
           (unsigned long long)tot_hot, (unsigned long long)tot_cold);
    printf("  FPGA fabric : %.1f cyc/tok = %.2f ms/tok = %.1f tok/s  (die %d C)\n",
           (double)tot_cyc / total_steps, (double)tot_cyc / total_steps / (afi * 1e3),
           (afi * 1e6) / ((double)tot_cyc / total_steps), temp_c);
    printf("  Host lm_head: %.2f ms/tok (AVX2+OpenMP)   Host I/O: %.3f ms/tok\n",
           t_head * 1e3 / (gen_cnt > 0 ? gen_cnt : 1), t_io * 1e3 / total_steps);
    printf("  END-TO-END  : %.2f ms/tok = %.1f tok/s!\n",
           wall * 1e3 / total_steps, total_steps / wall);
    if (!use_ext_hp) dma_free_pool(&own_hp);
    free(norm_f); free(emb_w); free(w_scale); free(emb_mant); free(emb_sh);
    free(xbuf); free(xf); free(xq); free(logits); free(out_ids);
    return 0;
}

static int run_gen(const char *dir, int n_gen, float temp, const char *ids_csv) {
    if (card_id >= 0xAA060003u) wr(0x0020, 0x03FFFFFFu); // restore 100% DDR3 mode
    return run_gen_core(dir, n_gen, temp, ids_csv, NULL, 0);
}

static int run_gen_hybrid(const char *dir, int hot_layers, int n_gen, float temp, const char *ids_csv) {
    if (card_id < 0xAA060003u) {
        fprintf(stderr, "ERROR: gen-hybrid requires card ID >= 0xAA060003\n");
        return 1;
    }
    char p_stat[512], p_full[512];
    snprintf(p_stat, sizeof p_stat, "%s/static.bin", dir);
    snprintf(p_full, sizeof p_full, "%s/experts_full.bin", dir);
    if (load_static(p_stat)) return 1;

    FILE *f = fopen(p_full, "rb");
    if (!f) { perror(p_full); return 1; }
    uint32_t hdr[4];
    if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0xAA455850u) {
        fprintf(stderr, "ERROR: bad experts_full.bin\n"); fclose(f); return 1;
    }
    uint32_t burst_b = hdr[1], n_slots = hdr[2], stride = hdr[3];
    uint32_t nlayers = rd(3) >> 24;
    if (hot_layers < 0) hot_layers = 0;
    if ((uint32_t)hot_layers > nlayers) hot_layers = (int)nlayers;
    uint32_t hot_limit = (uint32_t)hot_layers * stride;
    uint32_t cold_layers = nlayers - (uint32_t)hot_layers;
    uint64_t psz = hp_size();
    int cold_pages = (int)(((uint64_t)cold_layers * stride * 64ULL + psz - 1) / psz);

    dma_pool_t hp_ctrl = {0}, hp_cold = {0};
    if (dma_alloc_pool(&hp_ctrl, 1, 0)) { fclose(f); return 1; }
    if (cold_pages > 0 && dma_alloc_pool(&hp_cold, cold_pages, 1)) {
        dma_free_pool(&hp_ctrl); fclose(f); return 1;
    }

    wr(0x0012, 0);
    wr(0x0013, stride);
    wr(0x0020, hot_limit);
    wr_txs_addr(0x0021, 0x0025, psz); // COLD_TXS_BASE = page 1 (2 MiB on v4, 1 GiB on v5)

    uint32_t slot_stride_w = 1u;
    while (slot_stride_w < burst_b) slot_stride_w <<= 1;
    uint32_t rec_u32 = 1 + burst_b * 16;
    const uint32_t CHUNK = 4096; // 4096 slots x 512B = 2 MiB exact!
    uint32_t *buf = malloc((size_t)CHUNK * rec_u32 * 4);
    double t0 = now();
    uint64_t done = 0, n_hot = 0, n_cold = 0;

    while (done < n_slots) {
        uint32_t n = (n_slots - done > CHUNK) ? CHUNK : (uint32_t)(n_slots - done);
        if (fread(buf, 4, (size_t)n * rec_u32, f) != (size_t)n * rec_u32) {
            fprintf(stderr, "ERROR: short experts_full.bin\n");
            free(buf); fclose(f); dma_free_pool(&hp_cold); dma_free_pool(&hp_ctrl); return 1;
        }
        uint32_t a0 = buf[0];
        uint32_t a_last = buf[(size_t)(n - 1) * rec_u32];
        if (a_last < hot_limit) {
            // Entire 2 MiB chunk goes to on-card DDR3 via PCIe-DMA!
            memset(hp_ctrl.va, 0, (size_t)n * slot_stride_w * 64);
            for (uint32_t i = 0; i < n; i++)
                memcpy(hp_ctrl.va + (size_t)i * slot_stride_w * 64,
                       buf + (size_t)i * rec_u32 + 1, (size_t)burst_b * 64);
            __sync_synchronize();
            wr(0x001B, a0);
            wr(0x001C, 0);
            wr(0x001D, n * slot_stride_w);
            wr(0x0010, 1u << 6);
            if (wait_idle(1u << 6, 5.0)) {
                free(buf); fclose(f); dma_free_pool(&hp_cold); dma_free_pool(&hp_ctrl); return 1;
            }
            n_hot += n;
        } else {
            for (uint32_t i = 0; i < n; i++) {
                const uint32_t *r = buf + (size_t)i * rec_u32;
                uint32_t addr = r[0];
                if (addr < hot_limit) {
                    wr(0x001B, addr);
                    const uint32_t *p = r + 1;
                    for (uint32_t b = 0; b < burst_b; b++, p += 16)
                        for (uint32_t w = 0; w < 16; w++) wr(0x3800 + w, p[w]);
                    n_hot++;
                } else {
                    uint64_t off_b = (uint64_t)(addr - hot_limit) * 64ULL;
                    memcpy(hp_cold.va + off_b, r + 1, (size_t)burst_b * 64);
                    n_cold++;
                }
            }
        }
        done += n;
    }
    free(buf);
    fclose(f);
    __sync_synchronize();
    if (wait_idle(2, 2.0)) { dma_free_pool(&hp_cold); dma_free_pool(&hp_ctrl); return 1; }
    printf("GEN-HYBRID READY in %.3f s: hot=%llu slots (L0..%d DDR3), cold=%llu slots (L%d..%u in %d x %s Host RAM!)\n",
           now() - t0, (unsigned long long)n_hot, hot_layers - 1,
           (unsigned long long)n_cold, hot_layers, nlayers - 1, cold_pages, is_v5_1g() ? "1GiB" : "2MiB");

    int rc = run_gen_core(dir, n_gen, temp, ids_csv, &hp_ctrl, 1);
    dma_free_pool(&hp_cold);
    dma_free_pool(&hp_ctrl);
    return rc;
}

/* ---------- Persistent daemon mode: keeps emb_head + DMA hugepage + in-memory DayMemory hot ---------- */
// Daemon DMA layout: one hugepage shared by every card in the chain. Card k reads x_in at
// 0x2000*k and writes x_out + footer at 0x2000*k + 0x1000; each card's LUT entry 0 maps the
// same page. With one card this is the original layout (x_in 0x0000, x_out 0x1000).
typedef struct { volatile int32_t *xin, *xout; volatile uint32_t *ftr; uint32_t seq; } dchan_t;
static dchan_t dch[MAX_CARDS];

static int daemon_dma_setup(dma_pool_t *hp, uint32_t d) {
    sel(0);
    if (dma_alloc_pool(hp, 1, 0)) return 0;
    if (hp->page_sz >= DMA_ZERO_OFF + HP_SIZE_2M)
        memset(hp->va + DMA_ZERO_OFF, 0, HP_SIZE_2M);
    for (int k = 0; k < n_cards; k++) {
        if (phys[k] != k) continue;   // dry-run repeat: uses its card's channel
        sel(k);
        if (k > 0) {  // v5 1 GiB LUT (n_cards > 1 requires v5, checked in main)
            wr(0x0026, 0);
            wr(0x0027, (uint32_t)((hp->gpa[0] >> 30) & 0x3FFULL));
            (void)rd(0);
        }
        uint64_t base = 0x2000ULL * (uint64_t)phys[k];
        wr_txs_addr(0x001E, 0x0023, base);
        wr_txs_addr(0x001F, 0x0024, base + 0x1000ULL);
        dch[k].xin  = (volatile int32_t  *)(hp->va + base);
        dch[k].xout = (volatile int32_t  *)(hp->va + base + 0x1000);
        dch[k].ftr  = (volatile uint32_t *)(hp->va + base + 0x1000 + d * 4);
        dch[k].seq  = rd(9);
    }
    sel(0);
    return 1;
}

static int clear_state_all(void) {
    for (int k = 0; k < n_cards; k++) {
        sel(k);
        wr(0x0010, 1u << 1);
        if (wait_idle(1, 2.0)) return -1;
    }
    return 0;
}

/* ---- Mixer state save/load (ID >= 0xAA060005): every card's recurrent state <-> a DDR3 slot.
   Slots sit at 3 GiB, far above the expert tables, 1 MiB each (6 layers need 768 KiB). */
#define SV_REGION_W 0x3000000u
#define SV_SLOT_W   16384u
#define SV_NSLOT    48
#define PC_NSLOT    (SV_NSLOT - 1)   /* prompt-cache slots; the last one is the spec-decode rollback point */
#define SPEC_SLOT   (SV_NSLOT - 1)
static int sv_ok = 0;

static double sv_t[2] = {0, 0};   /* seconds spent in save [0] / load [1] */
static uint64_t sv_cnt[2] = {0, 0};
static int sv_kick_all(int slot, int load) {
    if (slot < 0 || slot >= SV_NSLOT) return -1;
    double t0 = now();
    for (int k = 0; k < n_cards; k++) {
        sel(k);
        wr(0x0028, SV_REGION_W + (uint32_t)slot * SV_SLOT_W);
        wr(0x0010, load ? (1u << 9) : (1u << 8));
    }
    for (int k = 0; k < n_cards; k++) {
        sel(k);
        if (wait_idle(1, 2.0)) { sel(0); return -1; }
    }
    sel(0);
    sv_t[load ? 1 : 0] += now() - t0; sv_cnt[load ? 1 : 0]++;
    return 0;
}

/* Prompt cache: token prefix -> slot holding the chain state after it, plus the last card's
   output for its final token (what predicts the next token). Lookup returns the longest entry
   that is a prefix of the request. */
typedef struct {
    int      n;          // tokens in the prefix (0 = free)
    int     *toks;
    int32_t *x_last;
    uint64_t used;
} pc_ent_t;
static pc_ent_t pc[PC_NSLOT];
static uint64_t pc_clock = 0, pc_hits = 0, pc_miss = 0, pc_saved_toks = 0;
static int pc_last_n = 0;   // tokens restored from the cache by the last PREFIX_RUN

static void pc_clear(void) { for (int i = 0; i < PC_NSLOT; i++) pc[i].n = 0; }

static int pc_lookup(const int *toks, int n, int *best_n) {
    int bi = -1, bn = 0;
    for (int i = 0; i < PC_NSLOT; i++) {
        if (pc[i].n <= bn || pc[i].n > n) continue;
        if (memcmp(pc[i].toks, toks, (size_t)pc[i].n * sizeof(int))) continue;
        bi = i; bn = pc[i].n;
    }
    *best_n = bn;
    return bi;
}

/* Longest common prefix between toks and any cache entry (need not be a whole entry). */
static int pc_common(const int *toks, int n) {
    int best = 0;
    for (int i = 0; i < PC_NSLOT; i++) {
        int m = pc[i].n < n ? pc[i].n : n, j = 0;
        while (j < m && pc[i].toks[j] == toks[j]) j++;
        if (j > best) best = j;
    }
    return best;
}

/* Save the live chain state as the entry for toks[0..n-1]; reuses an identical entry or the LRU. */
static int pc_store(const int *toks, int n, const int32_t *x_last, uint32_t d) {
    if (n < 1) return -1;
    int vi = -1;
    for (int i = 0; i < PC_NSLOT; i++)
        if (pc[i].n == n && !memcmp(pc[i].toks, toks, (size_t)n * sizeof(int))) { vi = i; break; }
    if (vi < 0) {
        uint64_t lo = UINT64_MAX;
        for (int i = 0; i < PC_NSLOT; i++) {
            if (!pc[i].n) { vi = i; break; }
            if (pc[i].used < lo) { lo = pc[i].used; vi = i; }
        }
    }
    pc[vi].n = 0;
    if (sv_kick_all(vi, 0)) return -1;
    pc[vi].toks   = realloc(pc[vi].toks, (size_t)n * sizeof(int));
    if (!pc[vi].x_last) pc[vi].x_last = malloc((size_t)d * 4);
    memcpy(pc[vi].toks, toks, (size_t)n * sizeof(int));
    memcpy(pc[vi].x_last, x_last, (size_t)d * 4);
    pc[vi].n    = n;
    pc[vi].used = ++pc_clock;
    return vi;
}

/* Prompt-lookup draft: find the latest earlier occurrence of the last ng tokens of seq (ng from
   3 down to min_ng) and propose the up to kmax tokens that followed it. Drafts stop before EOS (0)
   so an accepted draft never ends generation with the chain state past the reply. */
static int spec_draft(const int *seq, int n, int *out, int kmax, int min_ng) {
    if (kmax < 1) return 0;
    for (int ng = 3; ng >= min_ng; ng--) {
        if (n < ng + 1) continue;
        const int *pat = seq + n - ng;
        for (int i = n - ng - 1; i >= 0; i--) {
            if (memcmp(seq + i, pat, (size_t)ng * sizeof(int))) continue;
            int k = 0;
            while (k < kmax && i + ng + k < n && seq[i + ng + k] != 0) { out[k] = seq[i + ng + k]; k++; }
            if (k > 0) return k;
        }
    }
    return 0;
}

static int run_daemon(const char *dir) {
    const double afi = afi_mhz();
    char p_emb[512];
    snprintf(p_emb, sizeof p_emb, "%s/emb_head.bin", dir);
    FILE *f = fopen(p_emb, "rb");
    if (!f) { perror(p_emb); return 1; }
    uint32_t hdr[3];
    if (fread(hdr, 4, 3, f) != 3 || hdr[0] != 0xAA454D42u) {
        fprintf(stderr, "ERROR: bad emb_head.bin\n"); fclose(f); return 1;
    }
    uint32_t vsz = hdr[1], d = hdr[2];
    int32_t *norm_f   = malloc(d * 4);
    int8_t  *emb_w    = aligned_alloc(32, ((size_t)vsz * d + 31) & ~31ULL);
    float   *w_scale  = malloc(vsz * 4);
    int32_t *emb_mant = malloc(vsz * 4);
    int32_t *emb_sh   = malloc(vsz * 4);
    if (fread(norm_f,   4, d, f) != d ||
        fread(emb_w,    1, (size_t)vsz * d, f) != (size_t)vsz * d ||
        fread(w_scale,  4, vsz, f) != vsz ||
        fread(emb_mant, 4, vsz, f) != vsz ||
        fread(emb_sh,   4, vsz, f) != vsz) {
        fprintf(stderr, "ERROR: short emb_head.bin\n"); fclose(f); return 1;
    }
    fclose(f);

    dma_pool_t hp = {0};
    int use_dma = (card_id >= 0xAA060003u) && daemon_dma_setup(&hp, d);
    uint32_t young_mask[MAX_CARDS] = {0};
    uint32_t young_trace[MAX_CARDS] = {0};
    float *logits_buf = NULL;
    float *err_buf = NULL;

    int32_t *xbuf = malloc(d * 4);
    float   *xf   = malloc(d * 4);
    float   *hn   = malloc(d * 4);
    int16_t *xq   = aligned_alloc(32, ((size_t)d * 2 + 31) & ~31ULL);

    // In-memory Awake DayMemory (L2-normalized pre-lm_head hidden vectors -> next token)
    uint32_t dm_cap = 16384, dm_n = 0;
    float *dm_keys = malloc((size_t)dm_cap * d * sizeof(float));
    int   *dm_vals = malloc((size_t)dm_cap * sizeof(int));
    uint64_t total_toks_served = 0;
    uint32_t rng = (uint32_t)time(NULL) ^ 0x9E3779B9u;

    #define FPGA_STEP(tok_id, cyc_out) do { \
        const int8_t *_ew = emb_w + (size_t)(tok_id) * d; \
        int64_t _em = emb_mant[(tok_id)]; \
        int _es = emb_sh[(tok_id)] - 16; \
        for (uint32_t _j = 0; _j < d; _j++) xbuf[_j] = (int32_t)rsr64((int64_t)_ew[_j] * _em, _es); \
        for (int _k = 0; _k < n_cards; _k++) { \
            sel(_k); \
            if (use_dma) { \
                dchan_t *_c = &dch[phys[_k]]; \
                _c->seq++; \
                for (uint32_t _j = 0; _j < d; _j++) _c->xin[_j] = xbuf[_j]; \
                __sync_synchronize(); \
                wr(0x0010, 1u << 7); \
                double _t0 = now(); \
                unsigned _spin = 0; \
                while (_c->ftr[0] != _c->seq) { \
                    _mm_pause(); \
                    if (!(++_spin & 0xFFFFu) && now() - _t0 > 2.0) { \
                        fprintf(stderr, "ERROR: card %d DMA tok timeout\n", _k); goto done_daemon; \
                    } \
                } \
                __sync_synchronize(); \
                (cyc_out) += _c->ftr[1]; \
                for (uint32_t _j = 0; _j < d; _j++) xbuf[_j] = _c->xout[_j]; \
            } else { \
                for (uint32_t _j = 0; _j < d; _j++) wr(0x4000 + _j, (uint32_t)xbuf[_j]); \
                wr(0x0010, 1u << 0); \
                if (wait_idle(1, 2.0)) { fprintf(stderr, "ERROR: card %d tok timeout\n", _k); goto done_daemon; } \
                (cyc_out) += rd(2); \
                for (uint32_t _j = 0; _j < d; _j++) xbuf[_j] = (int32_t)rd(0x4000 + _j); \
            } \
        } \
    } while (0)

    #define COMPUTE_NORM_HIDDEN() do { \
        double _s2 = 0.0; \
        for (uint32_t _j = 0; _j < d; _j++) { \
            float _v = (float)xbuf[_j] * (1.0f / 65536.0f); \
            xf[_j] = _v; _s2 += (double)_v * (double)_v; \
        } \
        float _inv_rms = 1.0f / sqrtf((float)(_s2 / d) + 1e-6f); \
        double _hn2 = 0.0; \
        for (uint32_t _j = 0; _j < d; _j++) { \
            float _v = xf[_j] * _inv_rms * ((float)norm_f[_j] * (1.0f / 4096.0f)); \
            xf[_j] = _v; _hn2 += (double)_v * (double)_v; \
        } \
        float _inv_h = 1.0f / sqrtf((float)_hn2 + 1e-12f); \
        for (uint32_t _j = 0; _j < d; _j++) hn[_j] = xf[_j] * _inv_h; \
    } while (0)

    /* Overlapped chain pass for tokens known in advance (prompt, SCORE candidates, DM_WRITE):
       in time slot s card k runs token s-k, so all cards work at once instead of in turn. Each
       card sees the same inputs in the same order as FPGA_STEP, so results are bit-identical.
       Needs DMA and distinct cards; AA_NO_PIPE=1 turns it off for comparison. Fills pipe_out
       with the last card's output for every token. */
    int can_pipe = use_dma && n_cards > 1 && !getenv("AA_NO_PIPE");
    for (int k = 0; k < n_cards; k++) if (phys[k] != k) can_pipe = 0;
    int32_t *pipe_stage = malloc((size_t)MAX_CARDS * d * 4);
    int32_t *pipe_out   = malloc((size_t)4352 * d * 4);
    #define PIPE_RUN(toks_, n_seq, cyc_out) do { \
        for (int _s = 0; _s < (n_seq) + n_cards - 1; _s++) { \
            for (int _k = 0; _k < n_cards; _k++) { \
                int _i = _s - _k; \
                if (_i < 0 || _i >= (n_seq)) continue; \
                dchan_t *_c = &dch[_k]; \
                if (_k == 0) { \
                    int _t = (toks_)[_i]; \
                    const int8_t *_ew = emb_w + (size_t)_t * d; \
                    int64_t _em = emb_mant[_t]; \
                    int _es = emb_sh[_t] - 16; \
                    for (uint32_t _j = 0; _j < d; _j++) _c->xin[_j] = (int32_t)rsr64((int64_t)_ew[_j] * _em, _es); \
                } else { \
                    const int32_t *_src = pipe_stage + (size_t)(_k - 1) * d; \
                    for (uint32_t _j = 0; _j < d; _j++) _c->xin[_j] = _src[_j]; \
                } \
                _c->seq++; \
                __sync_synchronize(); \
                sel(_k); \
                wr(0x0010, 1u << 7); \
            } \
            for (int _k = 0; _k < n_cards; _k++) { \
                int _i = _s - _k; \
                if (_i < 0 || _i >= (n_seq)) continue; \
                dchan_t *_c = &dch[_k]; \
                double _t0 = now(); \
                unsigned _spin = 0; \
                while (_c->ftr[0] != _c->seq) { \
                    _mm_pause(); \
                    if (!(++_spin & 0xFFFFu) && now() - _t0 > 2.0) { \
                        fprintf(stderr, "ERROR: card %d DMA pipe timeout\n", _k); goto done_daemon; \
                    } \
                } \
                __sync_synchronize(); \
                (cyc_out) += _c->ftr[1]; \
                int32_t *_dst = (_k == n_cards - 1) ? pipe_out + (size_t)_i * d : pipe_stage + (size_t)_k * d; \
                for (uint32_t _j = 0; _j < d; _j++) _dst[_j] = _c->xout[_j]; \
            } \
        } \
    } while (0)

    /* State save/load needs every card on the v5 image and no dry-run repeats; AA_NO_CACHE=1 off. */
    sv_ok = !getenv("AA_NO_CACHE");
    for (int k = 0; k < n_cards; k++) {
        sel(k);
        if (phys[k] != k || card_id < 0xAA060005u || (rd(3) >> 24) * 2048u > SV_SLOT_W) sv_ok = 0;
    }
    sel(0);
    pc_clear();

    /* AA_SPEC=1 turns on speculative decoding for greedy GEN; it needs save/load and the pipe.
       AA_SPEC_K caps the draft length (default 8), AA_SPEC_NG the shortest n-gram match (2). */
    int spec_on = getenv("AA_SPEC") && atoi(getenv("AA_SPEC")) > 0 && sv_ok && can_pipe;
    int spec_kmax = getenv("AA_SPEC_K") ? atoi(getenv("AA_SPEC_K")) : 8;
    if (spec_kmax < 2) spec_kmax = 2;
    if (spec_kmax > 62) spec_kmax = 62;
    int spec_min_ng = getenv("AA_SPEC_NG") ? atoi(getenv("AA_SPEC_NG")) : 2;
    if (spec_min_ng < 1) spec_min_ng = 1;
    if (spec_min_ng > 3) spec_min_ng = 3;
    int spec_k = spec_kmax;

    /* Bring the chain to the state after toks[0..n-1] and leave that token's last-card output in
       xbuf: restore the longest cached prefix, feed the rest (saving a branch point where this
       request leaves an earlier one), then cache the whole prefix. Returns 0 or -1. */
    #define PREFIX_RUN(toks_, n_, cyc_out, rc_) do { \
        int _bn = 0, _bi = sv_ok ? pc_lookup((toks_), (n_), &_bn) : -1; \
        (rc_) = 0; \
        if (_bi >= 0) { \
            if (sv_kick_all(_bi, 1)) { (rc_) = -1; break; } \
            pc[_bi].used = ++pc_clock; pc_hits++; pc_saved_toks += (uint64_t)_bn; pc_last_n = _bn; \
            memcpy(xbuf, pc[_bi].x_last, d * 4); \
        } else { \
            if (sv_ok) pc_miss++; \
            pc_last_n = 0; \
            if (clear_state_all()) { (rc_) = -1; break; } \
        } \
        int _br = sv_ok ? pc_common((toks_), (n_)) : 0; \
        int _segs[2] = { (_br > _bn + 16 && _br < (n_)) ? _br : (n_), (n_) }; \
        int _at = _bn; \
        for (int _g = 0; _g < 2 && _at < (n_); _g++) { \
            int _end = _segs[_g]; \
            if (_end <= _at) continue; \
            if (can_pipe && _end - _at > 1) { \
                PIPE_RUN((toks_) + _at, _end - _at, cyc_out); \
                memcpy(xbuf, pipe_out + (size_t)(_end - _at - 1) * d, d * 4); \
            } else { \
                for (int _i = _at; _i < _end; _i++) FPGA_STEP((toks_)[_i], cyc_out); \
            } \
            _at = _end; \
            if (sv_ok && (_end != (n_) || _bn != (n_))) pc_store((toks_), _end, xbuf, d); \
        } \
    } while (0)

    /* Greedy/sampled next token from xbuf (the last card's output): full-vocab head on the host,
       plus the DayMemory mix. Used by GEN for every token, including spec-decode verification,
       so a verified draft token is picked by exactly the same arithmetic. */
    #define HEAD_PICK(nxt_, gate_, sim_) do { \
        COMPUTE_NORM_HIDDEN(); \
        float max_a = 1e-12f; \
        for (uint32_t j = 0; j < d; j++) { \
            float a = fabsf(xf[j]); \
            if (a > max_a) max_a = a; \
        } \
        float qscale = 16384.0f / max_a; \
        float inv_q  = max_a / 16384.0f; \
        for (uint32_t j = 0; j < d; j++) xq[j] = (int16_t)lrintf(xf[j] * qscale); \
 \
        enum { TOPK = 64, DM_K = 16 }; \
        int   tk_id[TOPK + DM_K]; \
        float tk_val[TOPK + DM_K]; \
        int   tk_n = 0; \
        float best_val = -1e30f; \
 \
        _Pragma("omp parallel") \
        { \
            int   l_id[TOPK]; \
            float l_val[TOPK]; \
            int   l_n = 0; \
            float l_min = -1e30f; \
            int   l_min_idx = 0; \
 \
            _Pragma("omp for schedule(static)") \
            for (uint32_t v = 0; v < vsz; v++) { \
                float s = (float)dot_i8_i16(emb_w + (size_t)v * d, xq, d) * (w_scale[v] * inv_q); \
                if (l_n < TOPK) { \
                    l_id[l_n] = (int)v; l_val[l_n] = s; \
                    if (l_n == 0 || s < l_min) { l_min = s; l_min_idx = l_n; } \
                    l_n++; \
                } else if (s > l_min) { \
                    l_id[l_min_idx] = (int)v; l_val[l_min_idx] = s; \
                    l_min = l_val[0]; l_min_idx = 0; \
                    for (int k = 1; k < TOPK; k++) \
                        if (l_val[k] < l_min) { l_min = l_val[k]; l_min_idx = k; } \
                } \
            } \
            _Pragma("omp critical") \
            { \
                for (int i = 0; i < l_n; i++) { \
                    if (l_val[i] > best_val) best_val = l_val[i]; \
                    if (tk_n < TOPK) { \
                        tk_id[tk_n] = l_id[i]; tk_val[tk_n] = l_val[i]; tk_n++; \
                    } else { \
                        int mi = 0; \
                        for (int k = 1; k < TOPK; k++) if (tk_val[k] < tk_val[mi]) mi = k; \
                        if (l_val[i] > tk_val[mi]) { tk_id[mi] = l_id[i]; tk_val[mi] = l_val[i]; } \
                    } \
                } \
            } \
        } \
 \
        float probs[TOPK + DM_K]; \
        double sum_e = 0.0; \
        float eff_t = (temp > 0.0f) ? temp : 1.0f; \
        for (int k = 0; k < tk_n; k++) { \
            float z = (tk_val[k] - best_val) / eff_t; \
            float pv = (z > -20.0f) ? expf(z) : 0.0f; \
            probs[k] = pv; sum_e += pv; \
        } \
        if (sum_e > 0.0) for (int k = 0; k < tk_n; k++) probs[k] /= (float)sum_e; \
 \
        float dm_max_sim = 0.0f, dm_gate = 0.0f; \
        if (use_dm && dm_n > 0) { \
            int   dk_idx[DM_K]; \
            float dk_sim[DM_K]; \
            int   dk_n = 0; \
            float dk_min = -2.0f; \
            int   dk_min_i = 0; \
            for (uint32_t m = 0; m < dm_n; m++) { \
                const float *kv = dm_keys + (size_t)m * d; \
                float s = 0.0f; \
                for (uint32_t j = 0; j < d; j++) s += hn[j] * kv[j]; \
                if (dk_n < DM_K) { \
                    dk_idx[dk_n] = (int)m; dk_sim[dk_n] = s; \
                    if (dk_n == 0 || s < dk_min) { dk_min = s; dk_min_i = dk_n; } \
                    dk_n++; \
                } else if (s > dk_min) { \
                    dk_idx[dk_min_i] = (int)m; dk_sim[dk_min_i] = s; \
                    dk_min = dk_sim[0]; dk_min_i = 0; \
                    for (int k = 1; k < DM_K; k++) \
                        if (dk_sim[k] < dk_min) { dk_min = dk_sim[k]; dk_min_i = k; } \
                } \
            } \
            for (int k = 0; k < dk_n; k++) if (dk_sim[k] > dm_max_sim) dm_max_sim = dk_sim[k]; \
            dm_gate = 0.92f / (1.0f + expf(-(dm_max_sim - 0.90f) / 0.02f)); \
            if (dm_gate > 0.005f) { \
                float kw[DM_K]; \
                double ksum = 0.0; \
                for (int k = 0; k < dk_n; k++) { \
                    float z = (dk_sim[k] - dm_max_sim) / 0.04f; \
                    kw[k] = (z > -20.0f) ? expf(z) : 0.0f; \
                    ksum += kw[k]; \
                } \
                for (int k = 0; k < tk_n; k++) probs[k] *= (1.0f - dm_gate); \
                for (int k = 0; k < dk_n; k++) { \
                    float add_p = dm_gate * (float)(kw[k] / (ksum + 1e-12)); \
                    int tid = dm_vals[dk_idx[k]]; \
                    int found = -1; \
                    for (int q = 0; q < tk_n; q++) if (tk_id[q] == tid) { found = q; break; } \
                    if (found >= 0) { \
                        probs[found] += add_p; \
                    } else if (tk_n < TOPK + DM_K) { \
                        tk_id[tk_n] = tid; probs[tk_n] = add_p; tk_n++; \
                    } \
                } \
            } \
        } \
 \
        int nxt = tk_id[0]; \
        if (temp <= 0.0f) { \
            float bp = -1.0f; \
            for (int k = 0; k < tk_n; k++) if (probs[k] > bp) { bp = probs[k]; nxt = tk_id[k]; } \
        } else { \
            double psum = 0.0; \
            for (int k = 0; k < tk_n; k++) psum += probs[k]; \
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; \
            double r = ((double)(rng & 0xFFFFFFu) / (double)0x1000000u) * psum; \
            double acc = 0.0; \
            for (int k = 0; k < tk_n; k++) { \
                acc += probs[k]; \
                if (acc >= r) { nxt = tk_id[k]; break; } \
            } \
        } \
        (nxt_) = nxt; (gate_) = dm_gate; (sim_) = dm_max_sim; \
    } while (0)

    printf("READY id=0x%08x dma=%d d=%u vsz=%u cards=%d pipe=%d cache=%d spec=%d\n", card_id, use_dma, d, vsz, n_cards, can_pipe, sv_ok, spec_on ? spec_kmax : 0);
    fflush(stdout);

    static char line[65536];
    static int prompt[4096];
    while (fgets(line, sizeof line, stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0) continue;

        if (!strcmp(line, "QUIT")) {
            printf("OK\n"); fflush(stdout); break;
        } else if (!strcmp(line, "STATUS")) {
            // Chain-wide: hottest die, weakest link; ddr_ok/pcie_l0 only if every card is OK.
            int die_c = -128, ddr_ok = 1, pcie_l0 = 1, gen = 99, lanes = 99;
            for (int k = 0; k < n_cards; k++) {
                sel(k);
                uint32_t st = rd(1), ext = rd(6);
                int dc = (int)((st >> 8) & 0xFF) - 128;
                if (dc > die_c) die_c = dc;
                if (((st >> 2) & 7) != 3) ddr_ok = 0;
                if (!((st >> 5) & 1)) pcie_l0 = 0;
                if ((int)((ext >> 14) & 3) < gen) gen = (int)((ext >> 14) & 3);
                if ((int)((ext >> 8) & 0xF) < lanes) lanes = (int)((ext >> 8) & 0xF);
            }
            sel(0);
            printf("STATUS id=0x%08x die_c=%d ddr_ok=%d pcie_l0=%d pcie_gen=%d pcie_lanes=%d dma=%d dm_entries=%u total_toks=%llu cards=%d\n",
                   card_id, die_c, ddr_ok, pcie_l0, gen, lanes, use_dma, dm_n, (unsigned long long)total_toks_served, n_cards);
            fflush(stdout);
        } else if (!strcmp(line, "CACHE")) {
            int used = 0;
            for (int i = 0; i < PC_NSLOT; i++) used += pc[i].n > 0;
            printf("CACHE on=%d slots=%d/%d hits=%llu miss=%llu saved_toks=%llu saves=%llu save_ms=%.3f loads=%llu load_ms=%.3f\n",
                   sv_ok, used, PC_NSLOT,
                   (unsigned long long)pc_hits, (unsigned long long)pc_miss, (unsigned long long)pc_saved_toks,
                   (unsigned long long)sv_cnt[0], sv_cnt[0] ? sv_t[0] * 1e3 / sv_cnt[0] : 0.0,
                   (unsigned long long)sv_cnt[1], sv_cnt[1] ? sv_t[1] * 1e3 / sv_cnt[1] : 0.0);
            fflush(stdout);
        } else if (!strcmp(line, "CACHE_CLEAR")) {
            pc_clear();
            printf("OK\n"); fflush(stdout);
        } else if (!strcmp(line, "DM_CLEAR")) {
            dm_n = 0;
            printf("OK dm_entries=0\n"); fflush(stdout);
        } else if (!strncmp(line, "PATCH ", 6) || !strncmp(line, "PATCHC ", 7)) {
            // PATCH <file> patches card 0; PATCHC <k> <file> patches card k of the chain.
            int pk = 0;
            const char *path = line + 6;
            if (line[5] == 'C') {
                char *e;
                pk = (int)strtol(line + 7, &e, 10);
                path = e;
                while (*path == ' ') path++;
            }
            if (pk < 0 || pk >= n_cards || !*path) { printf("ERR bad_card_or_path\n"); fflush(stdout); continue; }
            if (use_dma) dma_free_pool(&hp);
            sel(pk);
            int rc = load_experts(path);
            if (use_dma) use_dma = daemon_dma_setup(&hp, d);
            sel(0);
            pc_clear();   // cached states were computed with the old experts
            printf("%s card=%d path=%s\n", rc == 0 ? "OK" : "ERR", pk, path);
            fflush(stdout);
        } else if (!strncmp(line, "YCFG ", 5)) {
            // YCFG <card> <layer_mask> <trace_en> <base> <stride> <trace_base> <theta_q> <inv1mt_q>
            unsigned k, mask, ten, base, stride, tbase, th, i1;
            if (sscanf(line + 5, "%u %i %u %i %i %i %u %u", &k, &mask, &ten, &base, &stride, &tbase, &th, &i1) != 8
                || (int)k >= n_cards) { printf("ERR usage\n"); fflush(stdout); continue; }
            sel((int)k);
            if (!has_young()) { sel(0); printf("ERR no_young id=0x%08x\n", card_id); fflush(stdout); continue; }
            wr(0x0029, 0);
            wr(0x002A, base); wr(0x002B, stride); wr(0x002C, tbase);
            wr(0x002D, th & 0x1FFFFu); wr(0x002E, i1 & 0xFFFFFu);
            wr(0x0029, (mask & 0x7FFFFFFFu) | (ten ? 0x80000000u : 0));
            young_mask[k] = mask & 0x7FFFFFFFu;
            young_trace[k] = ten ? 1u : 0u;
            sel(0);
            pc_clear();   // cached states were computed without (or with other) young neurons
            printf("OK card=%u mask=0x%x trace=%u\n", k, mask, ten); fflush(stdout);
        } else if (!strncmp(line, "YMU ", 4) || !strncmp(line, "YWR ", 4)) {
            // YMU <card> <file> : load the per-layer query mean; YWR <card> <file> : write DDR3 beats
            char *e; int k = (int)strtol(line + 4, &e, 10);
            while (*e == ' ') e++;
            if (k < 0 || k >= n_cards || !*e) { printf("ERR usage\n"); fflush(stdout); continue; }
            sel(k);
            long rc = !has_young() ? -9 : (line[1] == 'M' ? young_load_mu(e) : young_write_file(e));
            sel(0);
            if (line[1] == 'W') pc_clear();
            printf("%s card=%d n=%ld\n", rc >= 0 ? "OK" : "ERR", k, rc); fflush(stdout);
        } else if (!strncmp(line, "YZERO ", 6)) {
            // YZERO <card> <addr> <beats>
            unsigned k, a0, nb;
            if (sscanf(line + 6, "%u %i %i", &k, &a0, &nb) != 3 || (int)k >= n_cards) { printf("ERR usage\n"); fflush(stdout); continue; }
            sel((int)k);
            int dma_zero_ok = use_dma && hp.page_sz >= DMA_ZERO_OFF + HP_SIZE_2M && is_v5_1g();
            long rc = has_young() ? young_zero_dma(a0, nb, dma_zero_ok) : -9;
            if (dma_zero_ok && nb >= 64) dch[phys[k]].seq = rd(9);   // bulk DMA bumps dma_seq
            sel(0);
            pc_clear();
            printf("%s card=%u n=%ld dma=%d\n", rc >= 0 ? "OK" : "ERR", k, rc, (dma_zero_ok && nb >= 64) ? 1 : 0); fflush(stdout);
        } else if (!strncmp(line, "YTRACE ", 7)) {
            // YTRACE <card> <trace_base> <nlayers> : 17 beats per layer (16 query beats + meta), hex
            unsigned k, tb, nl;
            if (sscanf(line + 7, "%u %i %u", &k, &tb, &nl) != 3 || (int)k >= n_cards) { printf("ERR usage\n"); fflush(stdout); continue; }
            sel((int)k);
            int ok = has_young();
            static char tout[17 * 16 * 9 * 32 + 64];
            int on = snprintf(tout, sizeof tout, "YTRACE card=%u", k);
            uint32_t w[16];
            for (unsigned l = 0; ok && l < nl && l < 32; l++)
                for (unsigned b = 0; ok && b < 17; b++) {
                    if (ddr_pio_read(tb + 32 * l + b, w)) { ok = 0; break; }
                    for (int j = 0; j < 16; j++) on += snprintf(tout + on, sizeof tout - on, " %08x", w[j]);
                }
            sel(0);
            if (ok) printf("%s\n", tout); else printf("ERR trace_read\n");
            fflush(stdout);
        } else if (!strncmp(line, "LEARN_BIN ", 10)) {
            /* LEARN_BIN <trace_base> <nlayers> <out_path> <tok_csv>
               Writes binary file for fast host ingestion (zero hex parsing + AVX2/OMP head_err):
                 u32 magic(0xAA4C524E), n_tok, d, n_cards, nl, n_active_total
                 u32 card_masks[n_cards] (only cards with young_trace[k] != 0)
                 For each token i in 0..n_tok-1:
                   f32 err[d] (valid for i < n_tok-1; zero for last token)
                   u32 wrong  (valid for i < n_tok-1; 0 for last token)
                   u32 trace[n_active_total * 17 * 16] (card k ascending, set bits l ascending) */
            unsigned tb, nl; int off = 0; char out_path[512];
            if (sscanf(line + 10, "%i %u %511s %n", &tb, &nl, out_path, &off) != 3 || nl > 32 || d > 4096) {
                printf("ERR usage\n"); fflush(stdout); continue;
            }
            char *p = line + 10 + off;
            int n_p = 0;
            while (*p && n_p < 4096) {
                char *e; long v = strtol(p, &e, 10);
                if (e == p) break;
                if (v >= 0 && v < (long)vsz) prompt[n_p++] = (int)v;
                p = (*e == ',') ? e + 1 : e;
            }
            if (n_p < 1 || clear_state_all()) { printf("ERR learn_args\n"); fflush(stdout); continue; }
            FILE *fo = fopen(out_path, "wb");
            if (!fo) { printf("ERR open_out\n"); fflush(stdout); continue; }
            if (!logits_buf) logits_buf = malloc((size_t)vsz * sizeof(float));
            if (!err_buf)    err_buf    = malloc((size_t)d * sizeof(float));
            uint32_t cmask[MAX_CARDS] = {0}, n_act = 0;
            for (int k = 0; k < n_cards; k++) {
                sel(k);
                if (has_young() && young_trace[k]) {
                    cmask[k] = young_mask[k] & ((nl == 32) ? 0xFFFFFFFFu : ((1u << nl) - 1u));
                    for (unsigned l = 0; l < nl; l++) if ((cmask[k] >> l) & 1u) n_act++;
                }
            }
            sel(0);
            uint32_t hdr[6] = {0xAA4C524Eu, (uint32_t)n_p, d, (uint32_t)n_cards, nl, n_act};
            (void)fwrite(hdr, 4, 6, fo);
            (void)fwrite(cmask, 4, (size_t)n_cards, fo);
            pc_last_n = 0;
            uint64_t cyc = 0;
            int ok = 1;
            double t_card = 0.0, t_pio = 0.0, t_head = 0.0;
            uint32_t tr_buf[17 * 16];
            for (int i = 0; ok && i < n_p; i++) {
                double t0 = now();
                FPGA_STEP(prompt[i], cyc);
                double t1 = now();
                t_card += t1 - t0;
                uint32_t wrong_u = 0;
                if (i + 1 < n_p) {
                    wrong_u = compute_head_err(xbuf, norm_f, emb_w, w_scale, vsz, d, prompt[i + 1], logits_buf, err_buf);
                } else {
                    memset(err_buf, 0, (size_t)d * sizeof(float));
                }
                double t2 = now();
                t_head += t2 - t1;
                (void)fwrite(err_buf, 4, d, fo);
                (void)fwrite(&wrong_u, 4, 1, fo);
                int can_d2h = use_dma && is_v5_1g() && hp.page_sz >= DMA_TRACE_OFF + (uint64_t)MAX_CARDS * DMA_TRACE_SLOT;
                if (can_d2h) {
                    for (int k = 0; k < n_cards; k++) {
                        sel(k);
                        if (!has_d2h()) can_d2h = 0;
                    }
                    sel(0);
                }
                if (can_d2h) {
                    uint32_t cmin[MAX_CARDS], cspan[MAX_CARDS];
                    for (int k = 0; k < n_cards; k++) {
                        cmin[k] = 0; cspan[k] = 0;
                        if (!cmask[k]) continue;
                        unsigned lo = 32, hi = 0;
                        for (unsigned l = 0; l < nl; l++)
                            if ((cmask[k] >> l) & 1u) { if (l < lo) lo = l; if (l > hi) hi = l; }
                        cmin[k] = lo;
                        cspan[k] = (hi - lo) * 32u + 17u;
                        if (cspan[k] > (DMA_TRACE_SLOT / 64ULL)) { ok = 0; break; }
                        sel(k);
                        wr(0x001B, tb + lo * 32u);
                        wr_txs_addr(0x001C, 0x0022, DMA_TRACE_OFF + (uint64_t)phys[k] * DMA_TRACE_SLOT);
                        wr(0x001D, cspan[k]);
                        wr(0x0010, 1u << 10); // dma_d2h_go
                    }
                    for (int k = 0; ok && k < n_cards; k++) {
                        if (!cmask[k]) continue;
                        sel(k);
                        if (wait_idle(1u << 6, 5.0)) { ok = 0; break; }
                        dch[phys[k]].seq = rd(9);
                    }
                    __sync_synchronize();
                    sel(0);
                    for (int k = 0; ok && k < n_cards; k++) {
                        if (!cmask[k]) continue;
                        const uint8_t *base = hp.va + DMA_TRACE_OFF + (uint64_t)phys[k] * DMA_TRACE_SLOT;
                        for (unsigned l = 0; l < nl; l++) {
                            if (!((cmask[k] >> l) & 1u)) continue;
                            (void)fwrite(base + (size_t)(l - cmin[k]) * 32u * 64u, 4, 17 * 16, fo);
                        }
                    }
                } else {
                    for (int k = 0; ok && k < n_cards; k++) {
                        if (!cmask[k]) continue;
                        sel(k);
                        for (unsigned l = 0; ok && l < nl; l++) {
                            if (!((cmask[k] >> l) & 1u)) continue;
                            for (unsigned b = 0; ok && b < 17; b++) {
                                if (ddr_pio_read(tb + 32 * l + b, tr_buf + b * 16)) { ok = 0; break; }
                            }
                            if (ok) (void)fwrite(tr_buf, 4, 17 * 16, fo);
                        }
                        sel(0);
                    }
                }
                t_pio += now() - t2;
            }
            if (ferror(fo)) ok = 0;
            fclose(fo);
            if (ok)
                printf("LEARN_BIN_DONE %d act=%u cyc=%llu card_ms=%.2f pio_ms=%.2f head_ms=%.2f\n",
                       n_p, n_act, (unsigned long long)cyc, t_card * 1e3, t_pio * 1e3, t_head * 1e3);
            else
                printf("ERR trace_read\n");
            fflush(stdout);
        } else if (!strncmp(line, "LEARN ", 6)) {
            /* LEARN <trace_base> <nlayers> <tok_csv> : run the tokens one at a time from a cleared state and,
               after each, print the final residual (F16 ints, "LH <i> ...") and every young card's per-layer
               trace ("LT <i> <card> ...", 17 beats per layer as in YTRACE), then "LEARN_DONE <n>". The host
               turns these into young-neuron writes (aa/young_host.py). Traces hold only the last token, so
               this steps singly instead of through the overlapped pipe. */
            unsigned tb, nl; int off = 0;
            if (sscanf(line + 6, "%i %u %n", &tb, &nl, &off) != 2 || nl > 32) { printf("ERR usage\n"); fflush(stdout); continue; }
            char *p = line + 6 + off;
            int n_p = 0;
            while (*p && n_p < 4096) {
                char *e; long v = strtol(p, &e, 10);
                if (e == p) break;
                if (v >= 0 && v < (long)vsz) prompt[n_p++] = (int)v;
                p = (*e == ',') ? e + 1 : e;
            }
            if (n_p < 1 || clear_state_all()) { printf("ERR learn_args\n"); fflush(stdout); continue; }
            pc_last_n = 0;
            uint64_t cyc = 0;
            int ok = 1;
            static char lout[17 * 16 * 9 * 32 + 64];
            for (int i = 0; ok && i < n_p; i++) {
                FPGA_STEP(prompt[i], cyc);
                int on = snprintf(lout, sizeof lout, "LH %d", i);
                for (uint32_t j = 0; j < d; j++) on += snprintf(lout + on, sizeof lout - on, " %08x", (uint32_t)xbuf[j]);
                printf("%s\n", lout);
                for (int k = 0; ok && k < n_cards; k++) {
                    sel(k);
                    if (!has_young()) { sel(0); continue; }
                    on = snprintf(lout, sizeof lout, "LT %d %d", i, k);
                    uint32_t w[16];
                    for (unsigned l = 0; ok && l < nl; l++)
                        for (unsigned b = 0; ok && b < 17; b++) {
                            if (ddr_pio_read(tb + 32 * l + b, w)) { ok = 0; break; }
                            for (int j = 0; j < 16; j++) on += snprintf(lout + on, sizeof lout - on, " %08x", w[j]);
                        }
                    sel(0);
                    if (ok) printf("%s\n", lout);
                }
            }
            if (ok) printf("LEARN_DONE %d cyc=%llu\n", n_p, (unsigned long long)cyc); else printf("ERR trace_read\n");
            fflush(stdout);
        } else if (!strncmp(line, "DM_WRITE ", 9)) {
            int n_p = 0;
            const char *p = line + 9;
            while (*p && n_p < 4096) {
                char *e; long v = strtol(p, &e, 10);
                if (e == p) break;
                if (v >= 0 && v < (long)vsz) prompt[n_p++] = (int)v;
                p = (*e == ',') ? e + 1 : e;
            }
            if (n_p < 2) { printf("ERR need>=2_toks\n"); fflush(stdout); continue; }
            double t0 = now();
            if (clear_state_all()) { printf("ERR state_clr\n"); fflush(stdout); continue; }
            uint64_t cyc = 0;
            int added = 0;
            if (can_pipe) PIPE_RUN(prompt, n_p - 1, cyc);
            for (int i = 0; i < n_p - 1; i++) {
                if (can_pipe) memcpy(xbuf, pipe_out + (size_t)i * d, d * 4);
                else FPGA_STEP(prompt[i], cyc);
                COMPUTE_NORM_HIDDEN();
                if (dm_n >= dm_cap) {
                    dm_cap *= 2;
                    dm_keys = realloc(dm_keys, (size_t)dm_cap * d * sizeof(float));
                    dm_vals = realloc(dm_vals, (size_t)dm_cap * sizeof(int));
                }
                memcpy(dm_keys + (size_t)dm_n * d, hn, d * sizeof(float));
                dm_vals[dm_n] = prompt[i + 1];
                dm_n++;
                added++;
            }
            total_toks_served += (uint64_t)added;
            double ms = (now() - t0) * 1e3;
            int die_c = (int)((rd(1) >> 8) & 0xFF) - 128;
            printf("OK added=%d dm_entries=%u ms=%.2f die_c=%d\n", added, dm_n, ms, die_c);
            fflush(stdout);
        } else if (!strncmp(line, "GEN ", 4)) {
            int n_gen = 64, use_dm = 1;
            float temp = 0.7f;
            char *p = line + 4;
            n_gen = (int)strtol(p, &p, 10);
            temp  = strtof(p, &p);
            use_dm = (int)strtol(p, &p, 10);
            while (*p == ' ') p++;
            int n_p = 0;
            while (*p && n_p < 4096) {
                char *e; long v = strtol(p, &e, 10);
                if (e == p) break;
                if (v >= 0 && v < (long)vsz) prompt[n_p++] = (int)v;
                p = (*e == ',') ? e + 1 : e;
            }
            if (n_p < 1 || n_gen < 1) { printf("ERR bad_gen_args\n"); fflush(stdout); continue; }
            if (n_gen > 2048) n_gen = 2048;

            double t0 = now();
            uint64_t tot_cyc = 0;
            int prc;
            PREFIX_RUN(prompt, n_p, tot_cyc, prc);
            if (prc) { printf("ERR state_prefix\n"); fflush(stdout); continue; }
            int cached_n = pc_last_n;
            int cur_tok = prompt[n_p - 1];
            int gen_emitted = 0;
            static int gen_seq[4096 + 2048];
            memcpy(gen_seq, prompt, (size_t)n_p * sizeof(int));

            /* Speculative decoding (greedy only, AA_SPEC=1): draft tokens by prompt lookup, save the
               chain state, run [cur, drafts...] through the overlapped pipe, keep the drafts the head
               agrees with plus one corrected/bonus token, and on a miss restore the state and re-feed
               only the accepted part. Output is identical to plain greedy stepping. */
            int done_gen = 0, sp_runs = 0, sp_draft = 0, sp_acc = 0, sp_toks = 0, pl_toks = 0;
            double sp_t = 0.0, sp_t_fix = 0.0, pl_t = 0.0, t_mark;
            int hp_nxt = 0; float hp_gate = 0.0f, hp_sim = 0.0f;
            #define EMIT_TOK(t_, g_, s_) do { \
                printf("TOK %d %.3f %.3f\n", (t_), (g_), (s_)); \
                fflush(stdout); \
                gen_seq[n_p + gen_emitted] = (t_); \
                gen_emitted++; \
                cur_tok = (t_); \
                if ((t_) == 0 || gen_emitted >= n_gen) done_gen = 1; \
            } while (0)
            HEAD_PICK(hp_nxt, hp_gate, hp_sim);
            EMIT_TOK(hp_nxt, hp_gate, hp_sim);
            while (!done_gen) {
                int K = 0;
                static int sp_tok[64];
                if (spec_on && temp <= 0.0f) {
                    int room = n_gen - gen_emitted - 1;
                    K = spec_draft(gen_seq, n_p + gen_emitted, sp_tok + 1, room < spec_k ? room : spec_k, spec_min_ng);
                    if (K < 2) K = 0;
                }
                if (K > 0) {
                    t_mark = now();
                    int em0 = gen_emitted;
                    sp_tok[0] = cur_tok;
                    sp_runs++; sp_draft += K;
                    if (sv_kick_all(SPEC_SLOT, 0)) { fprintf(stderr, "ERROR: spec save\n"); goto done_daemon; }
                    PIPE_RUN(sp_tok, K + 1, tot_cyc);
                    int j = 0;
                    for (int i = 0; i <= K && !done_gen; i++) {
                        memcpy(xbuf, pipe_out + (size_t)i * d, d * 4);
                        HEAD_PICK(hp_nxt, hp_gate, hp_sim);
                        int hit = (i < K && hp_nxt == sp_tok[i + 1]);
                        EMIT_TOK(hp_nxt, hp_gate, hp_sim);
                        if (!hit) break;
                        j++;
                    }
                    sp_acc += j;
                    double t_fix = now();
                    if (j < K) {
                        /* The chain ran past the last accepted token: roll back and re-feed. */
                        if (sv_kick_all(SPEC_SLOT, 1)) { fprintf(stderr, "ERROR: spec load\n"); goto done_daemon; }
                        if (j + 1 > 1) {
                            PIPE_RUN(sp_tok, j + 1, tot_cyc);
                            memcpy(xbuf, pipe_out + (size_t)j * d, d * 4);
                        } else {
                            FPGA_STEP(sp_tok[0], tot_cyc);
                        }
                        spec_k = (j + 1 > 2) ? j + 1 : 2;
                    } else {
                        spec_k = (spec_k + 2 < spec_kmax) ? spec_k + 2 : spec_kmax;
                    }
                    sp_t_fix += now() - t_fix; sp_t += now() - t_mark; sp_toks += gen_emitted - em0;
                    continue;
                }
                t_mark = now();
                FPGA_STEP(cur_tok, tot_cyc);
                HEAD_PICK(hp_nxt, hp_gate, hp_sim);
                EMIT_TOK(hp_nxt, hp_gate, hp_sim);
                pl_t += now() - t_mark; pl_toks++;
            }
            #undef EMIT_TOK
            /* Cache prompt + reply minus its last token (the live state now), so the next chat turn,
               which repeats both, only feeds its new text. */
            if (sv_ok && gen_emitted >= 2) pc_store(gen_seq, n_p + gen_emitted - 1, xbuf, d);
            double wall = now() - t0;
            int steps_done = n_p - cached_n + gen_emitted;
            total_toks_served += (uint64_t)steps_done;
            int die_c = (int)((rd(1) >> 8) & 0xFF) - 128;
            double fpga_tps = (tot_cyc > 0) ? ((afi * 1e6) * steps_done / (double)tot_cyc) : 0.0;
            double e2e_tps  = (wall > 0.0) ? (steps_done / wall) : 0.0;
            printf("DONE n_prompt=%d n_gen=%d fpga_tps=%.1f e2e_tps=%.1f wall_ms=%.2f die_c=%d cached=%d spec_runs=%d spec_draft=%d spec_acc=%d spec_toks=%d spec_ms=%.2f spec_fix_ms=%.2f plain_toks=%d plain_ms=%.2f\n",
                   n_p, gen_emitted, fpga_tps, e2e_tps, wall * 1e3, die_c, cached_n, sp_runs, sp_draft, sp_acc,
                   sp_toks, sp_t * 1e3, sp_t_fix * 1e3, pl_toks, pl_t * 1e3);
            fflush(stdout);
        } else if (!strncmp(line, "SCORE ", 6)) {
            /* SCORE <ctx_csv> <cand_csv>[;<cand_csv>...] -> "SCORES lp1,lp2,...": summed full-vocab
               log-prob of each candidate continuation after ctx (greedy head, no DayMemory). The
               recurrent state lives on the card and cannot be snapshotted, so ctx is replayed
               once per candidate. Used to restrict a tool name to the tools actually offered. */
            static float *lg = NULL;
            if (!lg) lg = malloc((size_t)vsz * sizeof(float));
            char *p = line + 6;
            int n_p = 0;
            while (*p && *p != ' ' && n_p < 4096) {
                char *e; long v = strtol(p, &e, 10);
                if (e == p) break;
                if (v >= 0 && v < (long)vsz) prompt[n_p++] = (int)v;
                p = (*e == ',') ? e + 1 : e;
            }
            while (*p == ' ') p++;
            if (n_p < 1 || !*p) { printf("ERR bad_score_args\n"); fflush(stdout); continue; }
            static char out[16384];
            int on = snprintf(out, sizeof out, "SCORES"), nc = 0, ok = 1;
            uint64_t tot_cyc = 0;

            /* log-prob of `target` from the last card's output in xbuf (full vocab, greedy head) */
            #define LOGPROB_X(target_, lp_out) do { \
                COMPUTE_NORM_HIDDEN(); \
                float _ma = 1e-12f; \
                for (uint32_t _j = 0; _j < d; _j++) { float _a = fabsf(xf[_j]); if (_a > _ma) _ma = _a; } \
                float _qs = 16384.0f / _ma, _iq = _ma / 16384.0f; \
                for (uint32_t _j = 0; _j < d; _j++) xq[_j] = (int16_t)lrintf(xf[_j] * _qs); \
                float _mx = -1e30f; \
                _Pragma("omp parallel for reduction(max:_mx) schedule(static)") \
                for (uint32_t _v = 0; _v < vsz; _v++) { \
                    float _sv = (float)dot_i8_i16(emb_w + (size_t)_v * d, xq, d) * (w_scale[_v] * _iq); \
                    lg[_v] = _sv; \
                    if (_sv > _mx) _mx = _sv; \
                } \
                double _se = 0.0; \
                _Pragma("omp parallel for reduction(+:_se) schedule(static)") \
                for (uint32_t _v = 0; _v < vsz; _v++) _se += exp((double)(lg[_v] - _mx)); \
                (lp_out) = (double)(lg[(target_)] - _mx) - log(_se); \
            } while (0)

            if (sv_ok) {
                /* ctx runs once (or comes from the cache); each candidate restores the ctx state. */
                static float *lg0 = NULL;
                if (!lg0) lg0 = malloc((size_t)vsz * sizeof(float));
                int prc;
                PREFIX_RUN(prompt, n_p, tot_cyc, prc);
                int bn = 0, ctx_slot = prc ? -1 : pc_lookup(prompt, n_p, &bn);
                if (ctx_slot < 0 || bn != n_p) { printf("ERR score_ctx\n"); fflush(stdout); continue; }
                double lp0_dummy;
                LOGPROB_X(0, lp0_dummy);
                (void)lp0_dummy;
                memcpy(lg0, lg, (size_t)vsz * sizeof(float));
                float mx0 = -1e30f;
                for (uint32_t v = 0; v < vsz; v++) if (lg0[v] > mx0) mx0 = lg0[v];
                double se0 = 0.0;
                for (uint32_t v = 0; v < vsz; v++) se0 += exp((double)(lg0[v] - mx0));
                double lse0 = log(se0);
                int live_ctx = 1;
                while (*p && ok && nc < 64) {
                    int cand[256], n_c = 0;
                    while (*p && *p != ';' && n_c < 256) {
                        char *e; long v = strtol(p, &e, 10);
                        if (e == p) { ok = 0; break; }
                        cand[n_c++] = (v >= 0 && v < (long)vsz) ? (int)v : 0;
                        p = (*e == ',') ? e + 1 : e;
                    }
                    if (*p == ';') p++;
                    if (!ok || n_c == 0) { ok = 0; break; }
                    double lp = (double)(lg0[cand[0]] - mx0) - lse0;
                    if (n_c > 1) {
                        if (!live_ctx && sv_kick_all(ctx_slot, 1)) { ok = 0; break; }
                        live_ctx = 0;
                        if (can_pipe && n_c - 1 > 1) PIPE_RUN(cand, n_c - 1, tot_cyc);
                        for (int i = 0; i < n_c - 1; i++) {
                            if (can_pipe && n_c - 1 > 1) memcpy(xbuf, pipe_out + (size_t)i * d, d * 4);
                            else FPGA_STEP(cand[i], tot_cyc);
                            double lpi;
                            LOGPROB_X(cand[i + 1], lpi);
                            lp += lpi;
                        }
                    }
                    on += snprintf(out + on, sizeof out - on, "%s%.4f", nc ? "," : " ", lp);
                    nc++;
                }
                if (!ok || nc == 0) { printf("ERR score_failed\n"); fflush(stdout); continue; }
                printf("%s\n", out); fflush(stdout);
                continue;
            }

            while (*p && ok && nc < 64) {
                int cand[256], n_c = 0;
                while (*p && *p != ';' && n_c < 256) {
                    char *e; long v = strtol(p, &e, 10);
                    if (e == p) { ok = 0; break; }
                    cand[n_c++] = (v >= 0 && v < (long)vsz) ? (int)v : 0;
                    p = (*e == ',') ? e + 1 : e;
                }
                if (*p == ';') p++;
                if (!ok || n_c == 0 || clear_state_all()) { ok = 0; break; }
                double lp = 0.0;
                static int seqb[4096 + 256];
                int n_s = n_p + n_c - 1;
                if (can_pipe) {
                    for (int i = 0; i < n_s; i++) seqb[i] = i < n_p ? prompt[i] : cand[i - n_p];
                    PIPE_RUN(seqb, n_s, tot_cyc);
                }
                for (int step = 0; step < n_s; step++) {
                    if (step < n_p - 1) { if (!can_pipe) FPGA_STEP(step < n_p ? prompt[step] : cand[step - n_p], tot_cyc); continue; }
                    if (can_pipe) memcpy(xbuf, pipe_out + (size_t)step * d, d * 4);
                    else FPGA_STEP(step < n_p ? prompt[step] : cand[step - n_p], tot_cyc);
                    int target = cand[step - n_p + 1];
                    COMPUTE_NORM_HIDDEN();
                    float max_a = 1e-12f;
                    for (uint32_t j = 0; j < d; j++) { float a = fabsf(xf[j]); if (a > max_a) max_a = a; }
                    float qscale = 16384.0f / max_a, inv_q = max_a / 16384.0f;
                    for (uint32_t j = 0; j < d; j++) xq[j] = (int16_t)lrintf(xf[j] * qscale);
                    float mx = -1e30f;
                    #pragma omp parallel for reduction(max:mx) schedule(static)
                    for (uint32_t v = 0; v < vsz; v++) {
                        float sv = (float)dot_i8_i16(emb_w + (size_t)v * d, xq, d) * (w_scale[v] * inv_q);
                        lg[v] = sv;
                        if (sv > mx) mx = sv;
                    }
                    double se = 0.0;
                    #pragma omp parallel for reduction(+:se) schedule(static)
                    for (uint32_t v = 0; v < vsz; v++) se += exp((double)(lg[v] - mx));
                    lp += (double)(lg[target] - mx) - log(se);
                }
                on += snprintf(out + on, sizeof out - on, "%s%.4f", nc ? "," : " ", lp);
                nc++;
            }
            if (!ok || nc == 0) { printf("ERR score_failed\n"); fflush(stdout); continue; }
            printf("%s\n", out); fflush(stdout);
        } else {
            printf("ERR unknown_cmd\n"); fflush(stdout);
        }
    }

done_daemon:
    #undef FPGA_STEP
    #undef COMPUTE_NORM_HIDDEN
    #undef PIPE_RUN
    #undef PREFIX_RUN
    #undef LOGPROB_X
    free(pipe_stage); free(pipe_out);
    free(logits_buf); free(err_buf);
    if (use_dma) dma_free_pool(&hp);
    free(dm_keys); free(dm_vals);
    free(norm_f); free(emb_w); free(w_scale); free(emb_mant); free(emb_sh);
    free(xbuf); free(xf); free(hn); free(xq);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <status|test-ddr3|test-dma|verify DIR|verify-hybrid DIR HOT_LAYERS|load-full DIR|patch-experts FILE|daemon DIR|serve|gen DIR N TEMP IDS> [resource0]\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    const char *res_arg = NULL;
    if (!strcmp(mode, "gen")) {
        if (argc < 6) { fprintf(stderr, "usage: %s gen DIR N TEMP IDS [resource0]\n", argv[0]); return 2; }
        if (argc > 6) res_arg = argv[6];
    } else if (!strcmp(mode, "gen-hybrid")) {
        if (argc < 7) { fprintf(stderr, "usage: %s gen-hybrid DIR HOT_LAYERS N TEMP IDS [resource0]\n", argv[0]); return 2; }
        if (argc > 7) res_arg = argv[7];
    } else if (!strcmp(mode, "verify-hybrid")) {
        if (argc < 4) { fprintf(stderr, "usage: %s verify-hybrid DIR HOT_LAYERS [resource0]\n", argv[0]); return 2; }
        if (argc > 4) res_arg = argv[4];
    } else if (!strcmp(mode, "verify") || !strcmp(mode, "load-full") || !strcmp(mode, "patch-experts") || !strcmp(mode, "daemon")) {
        if (argc < 3) { fprintf(stderr, "missing path argument\n"); return 2; }
        if (argc > 3) res_arg = argv[3];
    } else if (argc > 2) {
        res_arg = argv[2];
    }

    if (!strcmp(mode, "daemon") && res_arg && strchr(res_arg, ',')) {
        // daemon DIR res0,res1,... : one model chained across cards, in list order.
        char *list = strdup(res_arg), *save = NULL;
        const char *names[MAX_CARDS];
        uint32_t cfg0 = 0;
        n_cards = 0;
        for (char *r = strtok_r(list, ",", &save); r; r = strtok_r(NULL, ",", &save)) {
            if (n_cards >= MAX_CARDS) { fprintf(stderr, "ERROR: more than %d cards\n", MAX_CARDS); return 1; }
            phys[n_cards] = n_cards;
            for (int j = 0; j < n_cards; j++)
                if (!strcmp(names[j], r)) { phys[n_cards] = phys[j]; break; }
            names[n_cards] = r;
            if (phys[n_cards] != n_cards) {
                fprintf(stderr, "NOTE: %s listed again: chain stage %d reuses stage %d's card (dry run)\n",
                        r, n_cards, phys[n_cards]);
                bars[n_cards] = bars[phys[n_cards]];
                card_ids[n_cards] = card_ids[phys[n_cards]];
                n_cards++;
                continue;
            }
            if (open_bar(r)) return 1;
            if (card_id < 0xAA060004u) {
                fprintf(stderr, "ERROR: %s is ID 0x%08x; chaining needs v5 (0xAA060004)\n", r, card_id);
                return 1;
            }
            if (n_cards == 0) cfg0 = rd(3);
            else if (rd(3) != cfg0) {
                fprintf(stderr, "ERROR: %s config 0x%08x differs from card 0 (0x%08x)\n", r, rd(3), cfg0);
                return 1;
            }
            bars[n_cards] = bar;
            card_ids[n_cards] = card_id;
            n_cards++;
        }
        free(list);
        sel(0);
    } else {
        if (open_bar(res_arg)) return 1;
        bars[0] = bar;
        card_ids[0] = card_id;
    }
    if (!strcmp(mode, "status")) {
        print_status();
        return 0;
    } else if (!strcmp(mode, "test-ddr3")) {
        print_status();
        return test_ddr3();
    } else if (!strcmp(mode, "test-dma")) {
        print_status();
        return test_dma();
    } else if (!strcmp(mode, "verify")) {
        print_status();
        return run_verify_impl(argv[2], -1);
    } else if (!strcmp(mode, "verify-hybrid")) {
        print_status();
        return run_verify_impl(argv[2], atoi(argv[3]));
    } else if (!strcmp(mode, "load-full")) {
        print_status();
        char p_stat[512], p_full[512];
        snprintf(p_stat, sizeof p_stat, "%s/static.bin", argv[2]);
        snprintf(p_full, sizeof p_full, "%s/experts_full.bin", argv[2]);
        if (load_static(p_stat)) return 1;
        if (load_experts(p_full)) return 1;
        return 0;
    } else if (!strcmp(mode, "patch-experts")) {
        print_status();
        return load_experts(argv[2]) ? 1 : 0;
    } else if (!strcmp(mode, "daemon")) {
        return run_daemon(argv[2]);
    } else if (!strcmp(mode, "serve")) {
        return run_serve();
    } else if (!strcmp(mode, "gen")) {
        return run_gen(argv[2], atoi(argv[3]), (float)atof(argv[4]), argv[5]);
    } else if (!strcmp(mode, "gen-hybrid")) {
        return run_gen_hybrid(argv[2], atoi(argv[3]), atoi(argv[4]), (float)atof(argv[5]), argv[6]);
    }
    fprintf(stderr, "unknown mode: %s\n", mode);
    return 2;
}
