import sys, subprocess
# usage: hand_rows.py OUT FILES... -> one line per row accepted by train_nnue.py (same filter): hand eval, stm view, cp
PC = {1:'P',2:'N',3:'B',4:'R',5:'Q',6:'K'}
def fen(b, stm):
    out = []
    for r in range(7, -1, -1):
        s = ''; e = 0
        for f in range(8):
            v = ord(b[r*8+f]) - ord('a') - 6
            if v == 0: e += 1; continue
            if e: s += str(e); e = 0
            c = PC[abs(v)]; s += c if v > 0 else c.lower()
        if e: s += str(e)
        out.append(s)
    return '/'.join(out) + f" {stm} - - 0 1"
out, files = sys.argv[1], sys.argv[2:]
rows = []
for fn in files:
    for line in open(fn):
        f = line.split(None, 5)
        if len(f) < 4 or len(f[0]) != 64: continue
        if abs(int(f[2])) >= 30000: continue
        rows.append((f[0], f[1]))
inp = ''.join('features ' + fen(b, s) + '\n' for b, s in rows) + 'quit\n'
res = [l for l in subprocess.run(['/genome/target/release/genome'], input=inp, capture_output=True, text=True).stdout.split('\n') if l and l[0] in '-0123456789']
assert len(res) == len(rows), (len(res), len(rows))
with open(out, 'w') as o:
    for (b, s), l in zip(rows, res):
        e = float(l.split()[0]) * (1 if s == 'w' else -1)
        o.write('%g\n' % e)
print('rows', len(rows))
