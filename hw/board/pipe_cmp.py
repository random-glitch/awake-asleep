import subprocess, sys, time, random, os
D = os.path.expanduser("~/aa_card")
R = sys.argv[1]
B = D + "/e4-t4-2b-sft_fpga-L0-6"
random.seed(1)
ctx = [random.randrange(100, 16000) for _ in range(600)]
cands = [[random.randrange(100, 16000) for _ in range(n)] for n in (3, 8, 1, 12)]
score_cmd = "SCORE " + ",".join(map(str, ctx)) + " " + ";".join(",".join(map(str, c)) for c in cands)
gen_cmd = "GEN 24 0 0 " + ",".join(map(str, ctx))
def run(env_extra):
    env = ["env"] + env_extra
    p = subprocess.Popen(["sudo", "-n"] + env + [D + "/aa_pcie.pipe", "daemon", B, R], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1)
    while True:
        l = p.stdout.readline()
        if l.startswith("READY"): print(l.strip()); break
        if not l: raise SystemExit("daemon died")
    out = {}
    for name, cmd in (("score", score_cmd), ("gen", gen_cmd)):
        t = time.time(); p.stdin.write(cmd + "\n"); p.stdin.flush()
        lines = []
        while True:
            l = p.stdout.readline().strip(); lines.append(l)
            if l.startswith(("SCORES", "DONE", "ERR")): break
        out[name] = (time.time() - t, [x.split()[1] for x in lines if x.startswith("TOK")] if name == "gen" else lines[-1])
    p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(10)
    return out
a = run(["AA_NO_PIPE=1"]); b = run([])
for k in ("score", "gen"):
    print(k, "serial %.3fs  pipe %.3fs  x%.2f  identical=%s" % (a[k][0], b[k][0], a[k][0] / b[k][0], a[k][1] == b[k][1]))
print("serial", a["score"][1][:90]); print("pipe  ", b["score"][1][:90])
