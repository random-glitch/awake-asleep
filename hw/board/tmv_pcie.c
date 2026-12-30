// Run tmv test vectors on the card over PCIe: the same command files as tmv_card.tcl (cardtest.py
// make) and the same result lines (cardtest.py check), through BAR0 instead of the JTAG master.
//   cc -O2 -o tmv_pcie tmv_pcie.c
//   sudo ./tmv_pcie CMDFILE OUTFILE [/sys/bus/pci/devices/BDF/resource0]
// Without a path it takes the first 1172:00a7 device. Needs root (sysfs BAR mmap + enable).
#include <dirent.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define BAR_SIZE (1u << 18)
static volatile uint32_t *bar;

static uint32_t rd(uint32_t a) { return bar[a >> 2]; }
static void wr(uint32_t a, uint32_t v) { bar[a >> 2] = v; }
static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9;
}
static int readhex(const char *p, const char *name) {
    char f[512]; snprintf(f, sizeof f, "%s/%s", p, name);
    FILE *fp = fopen(f, "r"); if (!fp) return -1;
    unsigned v = 0; if (fscanf(fp, "%x", &v) != 1) v = 0;
    fclose(fp); return (int)v;
}
static int find_dev(char *out, size_t n) {
    DIR *d = opendir("/sys/bus/pci/devices"); struct dirent *e;
    if (!d) return -1;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char p[300]; snprintf(p, sizeof p, "/sys/bus/pci/devices/%s", e->d_name);
        if (readhex(p, "vendor") == 0x1172 && readhex(p, "device") == 0x00a7) {
            snprintf(out, n, "%s", p); closedir(d); return 0;
        }
    }
    closedir(d); return -1;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s CMDFILE OUTFILE [resource0]\n", argv[0]); return 2; }
    char dev[300], res[400];
    if (argc > 3) snprintf(res, sizeof res, "%s", argv[3]);
    else {
        if (find_dev(dev, sizeof dev)) { fprintf(stderr, "ERROR: no 1172:00a7 PCI device\n"); return 1; }
        char en[400]; snprintf(en, sizeof en, "%s/enable", dev);
        FILE *f = fopen(en, "w"); if (f) { fputs("1", f); fclose(f); }   // memory decode on
        snprintf(res, sizeof res, "%s/resource0", dev);
    }
    int fd = open(res, O_RDWR | O_SYNC);
    if (fd < 0) { perror(res); return 1; }
    bar = mmap(NULL, BAR_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (bar == MAP_FAILED) { perror("mmap"); return 1; }
    uint32_t id = rd(0);
    if (id != 0xAA7E0001) {
        fprintf(stderr, "ERROR: %s reads ID 0x%08x, not tmv_host's 0xAA7E0001\n", res, id); return 1;
    }
    uint32_t units = rd(0x10), lnk = rd(0x18);
    printf("tmv_host: UNITS %u DEPTH %u  link1 %04x flags %04x\n", units, rd(0x14), lnk & 0xffff, lnk >> 16);
    unsigned G = (units + 8) / 9;
    FILE *fi = fopen(argv[1], "r"), *fo = fopen(argv[2], "w");
    if (!fi || !fo) { perror("open"); return 1; }
    static char line[1 << 20];
    long nw = 0, nrun = 0; double t0 = now(), tw = 0;
    while (fgets(line, sizeof line, fi)) {
        char *s = line, *e;
        while (*s == ' ') s++;
        if (s[0] == 'w' && s[1] == ' ') {
            double ta = now();
            uint32_t a = strtoul(s + 2, &e, 0);
            for (s = e;; s = e) {
                uint32_t v = strtoul(s, &e, 0);
                if (e == s) break;
                wr(a, v); a += 4; nw++;
            }
            tw += now() - ta;
        } else if (!strncmp(s, "run ", 4)) {
            unsigned tok = strtoul(s + 4, &e, 0), pass = strtoul(e, &e, 0);
            wr(0x58, pass);
            wr(0x40, 1);
            double tb = now();
            while (rd(0x4) & 1)
                if (now() - tb > 5) { fprintf(stderr, "ERROR: busy timeout\n"); return 3; }
            fprintf(fo, "P %u %u %u %u", tok, pass, rd(0x8), rd(0xc));
            for (unsigned g = 0; g < G; g++)
                for (unsigned i = 0; i < 72; i++) fprintf(fo, " 0x%08x", rd(0x10000 + 512 * g + 4 * i));
            fputc('\n', fo);
            nrun++;
        }
    }
    fclose(fo);
    rd(0);   // a read after the last posted write: everything before it has landed
    double t = now() - t0;
    printf("done: %ld words written, %ld runs, %.2f s (writes %.1f MB/s)\n", nw, nrun, t,
           tw > 0 ? nw * 4 / tw / 1e6 : 0.0);
    return 0;
}
