# 凸多面体の詰め込みの S を、接触の多項式の連立方程式として高精度に解き、S を根にもつ整数係数の多項式と閉じた式を探す
#   python algebraic3d.py <記録> [--dps 120] [--tol 自動] [--maxdeg 24] [--quick]
#   --quick：ふるい分け用（60 桁、出発点をずらした解き直しなし）。結果に quick: true と書く。式が出たものは通常の設定で確かめ直す
#   <記録> は次のどれか
#     ・platonic-packing の記録の ID（例 cubincub_n37）：records/<問題>/<ID>.json を data/records/ に取ってきて使う
#     ・platonic-packing 形式のファイル（piece, container, s_full, pieces = [x, y, z, qw, qx, qy, qz] の並び）
#     ・単純な立方体の形式のファイル（n, S, X, Y, Z, R。立方体を立方体に入れる配置）
#   立体の厳密な座標は platonic-packing の src/solids_exact.json（data/src/ に取ってくる）。座標は最小多項式の根 θ の多項式
#
# 1. 接触を拾う（倍精度）：頂点が容器の面に乗る・頂点が相手の面に乗る・辺と辺が交わる。
#    向こうの配置は隙間 1e-7 ほどの余裕つきなので、接触とみなす幅は隙間の分布の切れ目から決める（--tol で指定も可）
# 2. 変数：S と、各立体の中心 c と四元数 q（スカラーが先）。回転は M(q)（q の 2 次式）で、|q|² = 1 を別の式として課す
#      頂点 v が容器の面（外向き法線 n、標準の容器での距離 h）に乗る：n·v - S h = 0
#      頂点 v が B の面（標準の B での法線 n、距離 h）に乗る：(R_B n)·(v - c_B) - h = 0
#      辺 (p, d) と辺 (p', d') が交わる：(p - p')·(d × d') = 0
# 3. 剛性：倍精度のヤコビ行列の核（接触を保ったままの動き）に S の成分がなければ、S は接触だけで決まる
# 4. 混合精度の反復改良：倍精度のヤコビ行列の擬似逆行列で修正量を求め、残差だけを高精度で計算する（複素数のステップで微分）。
#    核の向き（遊んでいる立体など）は擬似逆行列の最小ノルムの解で動かさない。出発点をずらした解き直しで S の一意性も確かめる。
#    接触を保つ動きの族があって S が族の上で 2 次で増える配置（最小点が特異点）は、止まった残差から S の信頼できる桁数を見積もる
# 5. mpmath.findpoly で整数係数の多項式を探し、4 次以下なら sympy で根号の式にする。結果は data/closed_forms/<ID>.json
import json, sys, os, re, math, random, argparse, itertools, urllib.request
from fractions import Fraction
import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__)); PP = os.path.join(HERE, "data")
# 取ってくる本家の版。既定は main、環境変数 CATALOGUE_REF に commit・タグを入れると固定できる（v1.5.2）
RAW = f"https://raw.githubusercontent.com/alejandrozu/platonic-packing/{os.environ.get('CATALOGUE_REF', 'main')}/"
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("--dps", type=int, default=120)
ap.add_argument("--tol", type=float, default=0.0); ap.add_argument("--maxdeg", type=int, default=24)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--rid", default=None); ap.add_argument("--outdir", default=None)   # 結果の名前と置き場所（一括解析の improved 用）
args = ap.parse_args(); DPS = 60 if args.quick else args.dps
mp.mp.dps = DPS + 20

def fetch(rel):
    p = os.path.join(PP, *rel.split("/"))
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); urllib.request.urlretrieve(RAW + rel, p)
    return p

# ---------- 記録を読む ----------
src = args.src
if not os.path.exists(src):
    src = fetch(f"records/{src.rsplit('_n', 1)[0]}/{src}.json")
rec = json.load(open(src, encoding="utf-8"))
if "pieces" in rec:
    rid = rec.get("record_id") or os.path.splitext(os.path.basename(src))[0]
    PIECE, CONT, S0 = rec["piece"], rec["container"], float(rec["s_full"])
    P0 = [list(map(float, p)) for p in rec["pieces"]]
else:   # 単純な立方体の形式：箱 [0, S]³ の立方体。軸 a_k = R[9i+3k : 9i+3k+3]、頂点 = c + Σ ±a_k/2
    rid = "ours_cubincub_n%d" % rec["n"]; PIECE = CONT = "cube"; S0 = float(rec["S"]); P0 = []
    for i in range(rec["n"]):
        a = [rec["R"][9*i+3*k: 9*i+3*k+3] for k in range(3)]
        M = np.array(a).T
        if np.linalg.det(M) < 0: M[:, 2] = -M[:, 2]          # 立方体としては同じ
        w = math.sqrt(max(0.0, 1 + M[0, 0] + M[1, 1] + M[2, 2]))/2
        if w > 0.1: q = [w, (M[2, 1]-M[1, 2])/(4*w), (M[0, 2]-M[2, 0])/(4*w), (M[1, 0]-M[0, 1])/(4*w)]
        else:
            k = int(np.argmax([M[0, 0], M[1, 1], M[2, 2]])); i1, i2 = (k+1) % 3, (k+2) % 3
            t = math.sqrt(max(0.0, 1 + M[k, k] - M[i1, i1] - M[i2, i2]))/2; q = [0.0]*4
            q[0] = (M[i2, i1]-M[i1, i2])/(4*t); q[1+k] = t; q[1+i1] = (M[i1, k]+M[k, i1])/(4*t); q[1+i2] = (M[i2, k]+M[k, i2])/(4*t)
        c = [rec["X"][i]-S0/2, rec["Y"][i]-S0/2, rec["Z"][i]-S0/2]; P0.append(c + q)
n = len(P0)

# ---------- 立体（厳密な座標を高精度で） ----------
SOL = json.load(open(fetch("src/solids_exact.json"), encoding="utf-8"))
def fr(s): f = Fraction(s); return mp.mpf(f.numerator)/f.denominator
def solid(name):
    e = SOL[name]
    co = [fr(c) for c in e["minpoly"]]; lo, hi = (fr(t) for t in e["interval"])
    f = lambda t: sum(c*t**k for k, c in enumerate(co))
    th = -co[0]/co[1] if len(co) == 2 else mp.findroot(f, (lo+hi)/2)
    assert lo - mp.mpf(10)**-25 <= th <= hi + mp.mpf(10)**-25
    V = [[sum(fr(c)*th**k for k, c in enumerate(comp)) for comp in v] for v in e["V"]]
    if e.get("D") is not None:   # スナブ立方体・スナブ十二面体とその双対：頂点に共通の倍率 λ = 1/√D(θ) を掛ける（向こうの certify_general.py と同じ）
        lam = 1/mp.sqrt(sum(fr(c)*th**k for k, c in enumerate(e["D"]))); V = [[t*lam for t in v] for v in V]
    F, Nn, H = e["faces"], [], []
    for f_ in F:
        a, b, c = (V[j] for j in f_[:3])
        u = [b[k]-a[k] for k in range(3)]; w = [c[k]-a[k] for k in range(3)]
        nn = [u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]]
        L = mp.sqrt(sum(t*t for t in nn)); nn = [t/L for t in nn]; h = sum(nn[k]*a[k] for k in range(3))
        if h < 0: nn = [-t for t in nn]; h = -h
        Nn.append(nn); H.append(h)
    E = sorted({tuple(sorted((f_[k], f_[(k+1) % len(f_)]))) for f_ in F for k in range(len(f_))})
    flt = lambda m: [[float(t) for t in r] for r in m]
    return dict(V=V, N=Nn, H=H, E=E, Vf=flt(V), Nf=flt(Nn), Hf=[float(h) for h in H],
                rad=max(math.sqrt(sum(float(t)**2 for t in v)) for v in V))
PC, CC = solid(PIECE), solid(CONT)

# ---------- 幾何（float と mpf のどちらでも動く） ----------
NV = 1 + 7*n
def geo(x, i):
    o = 1 + 7*i; c = x[o:o+3]; w, a, b, d = x[o+3:o+7]
    R = [[w*w+a*a-b*b-d*d, 2*(a*b-w*d), 2*(a*d+w*b)],
         [2*(a*b+w*d), w*w-a*a+b*b-d*d, 2*(b*d-w*a)],
         [2*(a*d-w*b), 2*(b*d+w*a), w*w-a*a-b*b+d*d]]
    return c, R
def rot(R, v): return [R[k][0]*v[0]+R[k][1]*v[1]+R[k][2]*v[2] for k in range(3)]
def wv(g, v): c, R = g; r = rot(R, v); return [c[k]+r[k] for k in range(3)]
def dot(u, v): return u[0]*v[0]+u[1]*v[1]+u[2]*v[2]
def cross(u, v): return [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]

def eqval(e, x, G, hp):
    V, N, H = (PC["V"], PC["N"], PC["H"]) if hp else (PC["Vf"], PC["Nf"], PC["Hf"])
    t = e[0]
    if t == "q":
        o = 1 + 7*e[1]; return sum(z*z for z in x[o+3:o+7]) - 1
    if t == "w":
        _, i, v, f = e; CN, CH = (CC["N"], CC["H"]) if hp else (CC["Nf"], CC["Hf"])
        return dot(CN[f], wv(G[i], V[v])) - x[0]*CH[f]
    if t == "vf":
        _, a, v, b, g = e; p = wv(G[a], V[v]); cb = G[b][0]
        return dot(rot(G[b][1], N[g]), [p[k]-cb[k] for k in range(3)]) - H[g]
    _, a, ea, b, eb = e
    p0, p1 = wv(G[a], V[PC["E"][ea][0]]), wv(G[a], V[PC["E"][ea][1]])
    q0, q1 = wv(G[b], V[PC["E"][eb][0]]), wv(G[b], V[PC["E"][eb][1]])
    d = [p1[k]-p0[k] for k in range(3)]; d2 = [q1[k]-q0[k] for k in range(3)]
    return dot([p0[k]-q0[k] for k in range(3)], cross(d, d2))

# ---------- 1. 接触を拾う ----------
x0 = [S0] + [v for p in P0 for v in p]
for i in range(n):                                    # 四元数を正規化しておく
    o = 1 + 7*i; L = math.sqrt(sum(t*t for t in x0[o+3:o+7])); x0[o+3:o+7] = [t/L for t in x0[o+3:o+7]]
Gf = [geo(x0, i) for i in range(n)]
WV = [[wv(Gf[i], v) for v in PC["Vf"]] for i in range(n)]
cand = []                                             # (隙間, 式)
for i in range(n):
    for v, p in enumerate(WV[i]):
        for f in range(len(CC["Nf"])):
            gap = S0*CC["Hf"][f] - dot(CC["Nf"][f], p)
            if gap < 1e-2: cand.append((gap, ("w", i, v, f)))
for A, B in itertools.combinations(range(n), 2):
    if math.dist(Gf[A][0], Gf[B][0]) > 2*PC["rad"] + 1e-2: continue
    for a, b in ((A, B), (B, A)):                     # a の頂点が b の面に乗るか
        NB = [rot(Gf[b][1], nn) for nn in PC["Nf"]]
        for v, p in enumerate(WV[a]):
            vals = [dot(NB[g], [p[k]-Gf[b][0][k] for k in range(3)]) - PC["Hf"][g] for g in range(len(NB))]
            d = max(vals)
            if d < 1e-2:
                for g, t in enumerate(vals):
                    if t > -1e-2: cand.append((max(d, -t), ("vf", a, v, b, g)))
    for ea, (a0, a1) in enumerate(PC["E"]):           # 辺と辺（両方の辺の内部で、平行でないもの）
        p, u = WV[A][a0], [WV[A][a1][k]-WV[A][a0][k] for k in range(3)]
        for eb, (b0, b1) in enumerate(PC["E"]):
            q, w = WV[B][b0], [WV[B][b1][k]-WV[B][b0][k] for k in range(3)]
            uu, ww, uw = dot(u, u), dot(w, w), dot(u, w); r = [p[k]-q[k] for k in range(3)]
            den = uu*ww - uw*uw
            if den < 1e-8*uu*ww: continue
            s = (uw*dot(w, r) - ww*dot(u, r))/den; t = (uu*dot(w, r) - uw*dot(u, r))/den
            if not (1e-6 < s < 1-1e-6 and 1e-6 < t < 1-1e-6): continue
            dist = math.dist([p[k]+s*u[k] for k in range(3)], [q[k]+t*w[k] for k in range(3)])
            if dist < 1e-2: cand.append((dist, ("ee", A, ea, B, eb)))
gaps = sorted(max(abs(g), 1e-16) for g, _ in cand) + [1e-2]   # 1e-2 は番兵（それより大きい隙間は拾っていない）
if args.tol: TOL = args.tol
else:   # 1e-4 より下で、隣どうしの比がいちばん大きい切れ目
    best = (0, 1e-6)
    for g1, g2 in zip(gaps, gaps[1:]):
        if g1 < 1e-4 and g2/g1 > best[0]: best = (g2/g1, math.sqrt(g1*g2))
    TOL = best[1]
    lo = max([g for g in gaps if g < TOL], default=0); hi = min([g for g in gaps if g > TOL], default=float("inf"))
    print(f"接触の幅 {TOL:.1e}（接触の最大の隙間 {lo:.1e}、接触でない最小の隙間 {hi:.1e}、比 {best[0]:.1e}）")
eqs = [("q", i) for i in range(n)] + list(dict.fromkeys(e for g, e in cand if abs(g) < TOL))
kinds = {k: sum(1 for e in eqs if e[0] == k) for k in ("w", "vf", "ee")}
if args.rid: rid = args.rid
print(f"{rid}：{PIECE} {n} 個 in {CONT}、S0 = {S0}。接触：容器の面 {kinds['w']}、頂点と面 {kinds['vf']}、辺と辺 {kinds['ee']}")
of = [[] for _ in range(n)]                            # 立体ごとに、それを含む式
for k, e in enumerate(eqs):
    for i in ({e[1]} if e[0] in ("q", "w") else {e[1], e[3]}): of[i].append(k)
wall = [k for k, e in enumerate(eqs) if e[0] == "w"]

# ---------- 2〜3. ヤコビ行列（倍精度、複素数のステップ）と剛性 ----------
# 式はすべて多項式なので、f(x + ih) の虚部 / h が引き算の桁落ちなしに微分を与える（差分だと誤差 1e-9 で、反復改良が 1e-20 で止まった）
def jac(x):
    x = [float(t) for t in x]; G = [geo(x, i) for i in range(n)]; J = np.zeros((len(eqs), NV)); h = 1e-30
    for k in wall: J[k, 0] = -CC["Hf"][eqs[k][3]]
    for i in range(n):
        for j in range(7):
            col = 1 + 7*i + j; xp = list(x); xp[col] += 1j*h
            Gp = list(G); Gp[i] = geo(xp, i)
            for k in of[i]: J[k, col] = eqval(eqs[k], xp, Gp, False).imag/h
    return J
def pinv_info(J, rel=1e-8, krel=None):
    # 式が変数より多いときは薄い特異値分解（n = 81 の 4395 × 568 で、左特異ベクトルを全部作ると 1 回 42 秒かかっていた）
    U, sv, Vt = np.linalg.svd(J, full_matrices=J.shape[0] < J.shape[1])
    rank = int((sv > rel*sv[0]).sum()); krank = rank if krel is None else int((sv > krel*sv[0]).sum())
    P = (Vt[:rank].T / sv[:rank]) @ U[:, :rank].T
    return P, krank, sv, Vt[krank:]
def indep_rows(J, tol=1e-10):
    """独立な式（行）を前から貪欲に選ぶ（グラム・シュミット）"""
    B = np.zeros((J.shape[1], J.shape[1])); r = 0; keep = []
    for k, row in enumerate(J):
        nr = np.linalg.norm(row)
        if nr == 0: continue
        v = row - B[:r].T @ (B[:r] @ row); v = v - B[:r].T @ (B[:r] @ v)
        nv = np.linalg.norm(v)
        if nv > tol*nr and r < J.shape[1]: B[r] = v/nv; r += 1; keep.append(k)
    return keep
def use_rows(idx):
    """解くのに使う式を ALL[idx] にする（重複した接触の式を落とすと、高精度の残差の計算が式の数に比例して速くなる）"""
    global eqs, of, wall
    eqs = [ALL[k] for k in idx]; of = [[] for _ in range(n)]
    for k, e in enumerate(eqs):
        for i in ({e[1]} if e[0] in ("q", "w") else {e[1], e[3]}): of[i].append(k)
    wall = [k for k, e in enumerate(eqs) if e[0] == "w"]
def resid(x):
    G = [geo(x, i) for i in range(n)]; return [eqval(e, x, G, True) for e in eqs]

# ---------- 4. 混合精度の反復改良 ----------
# 接触を保つ動きの族があり、族に沿うと S が 2 次で増える配置では、最小点が族の枝の交わる特異点になる（n = 29 の 45° 回った立方体）。
# そこではヤコビ行列の特異値がほぼ 0（2e-15）になり、倍精度のヤコビ行列ではその向きのずれ t を 1e-16 より細かく扱えず、残差が t² ≈ 1e-32 で止まる。
# S の誤差も t² 程度なので、止まった残差から S の信頼できる桁数を見積もる。擬似逆行列の特異値の切り捨ては相対 1e-12
# （1e-8 では t ≈ 1e-9 の折り目の向きまで捨ててしまい、出発点をずらした解き直しが残差 1e-18 で止まった）
def solve(xs, label, quiet=False, P0=None):
    # P0：使い回す擬似逆行列（族の上の最小化での射影。止まったら一度だけ作り直す）
    x = [mp.mpf(t) for t in xs]; P = P0; fixed = P0 is not None; hist = []
    for it in range(300):
        F = resid(x); res = max(abs(t) for t in F); hist.append(res)
        if not quiet and (it % 10 == 0 or res < mp.mpf(10)**(-DPS)): print(f"  {label} {it}: 残差 {mp.nstr(res, 3)}  S = {mp.nstr(x[0], 25)}", flush=True)
        if res < mp.mpf(10)**(-DPS): return x, res
        if fixed and len(hist) > 4 and hist[-1] > hist[-3]*mp.mpf("0.1"):
            P = None; fixed = False; hist = hist[-1:]
        if len(hist) > 8 and hist[-1] > hist[-6]*mp.mpf("0.1"):
            if not quiet:
                bad = sorted(range(len(F)), key=lambda k: -abs(F[k]))[:3]
                print(f"  {label}：残差が {mp.nstr(res, 3)} で止まった。残差の大きい式：" + "、".join(f"{eqs[k]} {mp.nstr(F[k], 2)}" for k in bad))
            return x, res
        if P is None or (not fixed and (res > 1e-12 or it < 4)): P, *_ = pinv_info(jac(x), 1e-12)
        sc = res if res > 0 else mp.mpf(1)              # 残差で割ってから倍精度に（そのままだと 1e-308 を下回って残差が 5e-323 で止まり、320 桁より上に行けなかった）
        dx = P @ np.array([float(t/sc) for t in F])
        x = [xi - sc*mp.mpf(float(d)) for xi, d in zip(x, dx)]
    return x, res

# 接触を保ったまま連続に動く族があると、残差 10^-DPS まで収束した解でも族の上の最小点とは限らない（立方体 n = 9 は最小点から
# t ≈ 1e-15 ずれた点に収束し、S が 2e-30 大きかった）。核の基底 V（倍精度、k 本）を固定し、S(c) = proj(x + Σ c_j v_j) の S 成分の
# 最小点を、核の向きのニュートン法で求める。
# CF26（2026-11-22）：以前は勾配の向きの最急降下（1 次元のニュートン法の直線探索つき）を 12 回で打ち切っても「済」を返し、
# 核が 2〜25 本で曲率がそろっていない件で勾配が 1e-12 ほど残って s が 15〜26 桁で止まっていた（区分 C の 14 件、CF20）。今のやり方は
#   (1) ヘッセ行列 H を低い桁（DPS 45、h = 1e-11）の差分で作る（2k² 回の射影。ずらした解き直しでは V・H を使い回す）
#   (2) H の負の固有値は、その固有ベクトルの向きに高い桁（h = 10^-(DPS/4)）で曲率を測り直す。低い桁の H には −1e-11〜−4e-9 ほどの
#       見かけの負の固有値が出る（CF20）。測り直して −1e-25 を下回るものだけを鞍点とし、ほかは測り直した値に置き換える
#   (3) 高い桁で勾配を中心差分（h = 10^-(DPS/3)）で求め、c = −H⁺ g。H⁺ で消える向き（S が平らな向き）の勾配が残れば、その向きに
#       1 次元の直線探索も足す（data/closed_forms_galois/cf20_resolve.py と同じ）
#   (4) 出発点で作った H は最小点までの移動の分だけずれていて、勾配が 1 回で 1e-6 倍ずつしか下がらない（正八面体 n = 2：移動 5e-7）。
#       1 回で 1e-4 倍（核 6 本以下は 1e-8 倍）より下がらなければ、その点で H を 1 回だけ作り直す（n = 2 は 9 回 → 5 回、作り直した後は 1 回で 1e-12 倍）
#   (5) 勾配が 10^-(DPS/2 - 5) を下回れば「済」、下がらなくなったか 15 回で下回らなければ「打ち切り」。どちらも 勾配² / 最小の正の曲率 を
#       S の誤差の見積もりとして MINFO に残し、桁数の見積もりに入れる
# 射影が残差の下限で止まる特異点（n = 29）では使えないので、そのときは止まった残差から桁数を決める
MINFO = {}; MINC = {}; MIN_ITERS = 15; MAXK_NEWTON = 30
class Saddle(Exception): pass
def minimize_sd(x, label, Pb, V):
    """核が MAXK_NEWTON 本より多いとき（H に 2k² 回の射影が要って重い：立方体 n = 34 は 180 本）は以前の最急降下。
    勾配の向きに 1 次元のニュートン法で動かす（正確な直線探索つき）。12 回で下回らなければ「打ち切り」"""
    hh = mp.mpf(10)**(-(DPS//3)); thr = mp.mpf(10)**(-(DPS//2-5))
    def proj(y):
        z, r = solve(y, "", quiet=True, P0=Pb)
        if r > mp.mpf(10)**(-DPS): raise ArithmeticError
        return z
    def along(x, d, t): return proj([xi + t*di for xi, di in zip(x, d)])
    for rnd in range(13):
        if rnd: Pb, _, _, V = pinv_info(jac(x), 1e-12, 1e-11)
        Vm = [[mp.mpf(float(t)) for t in v] for v in V]
        g = [(along(x, v, hh)[0] - along(x, v, -hh)[0])/(2*hh) for v in Vm]; gn = max(abs(t) for t in g)
        if gn < thr: mn = "済" if rnd else "なし"; break
        if rnd == 12: mn = "打ち切り"; break
        d = [sum(g[j]*Vm[j][i] for j in range(len(Vm)))/gn for i in range(NV)]
        Sp, Sm = along(x, d, hh)[0], along(x, d, -hh)[0]
        sl, cv = (Sp - Sm)/(2*hh), (Sp + Sm - 2*x[0])/hh**2
        if cv <= 0:
            print(f"  {label}：族の上で S の曲率が正でない（{mp.nstr(cv, 3)}）→ 等式の上の鞍点（力のかからない接触の錐は見ていない、CF31）"); MINFO[label] = dict(kernel=len(V), status="鞍点"); raise Saddle
        t = -sl/cv; x = along(x, d, t)
        print(f"  {label}：族の上で最小化 {rnd+1}（勾配 {mp.nstr(gn, 2)}、曲率 {mp.nstr(cv, 3)}、動かした量 {mp.nstr(abs(t), 2)}）S = {mp.nstr(x[0], 40)}", flush=True)
    if mn == "なし": return x, mn
    gerr = gn**2/abs(cv) if rnd else mp.mpf(0)
    if mn == "打ち切り": print(f"  {label}：族の上の最小化を打ち切った（12 回、勾配 {mp.nstr(gn, 3)}、S の誤差の見積もり {mp.nstr(gerr, 3)}）")
    MINFO[label] = dict(kernel=len(V), method="最急降下", iters=rnd, grad=mp.nstr(gn, 3), grad_err=mp.nstr(gerr, 3), status=mn)
    return x, mn
def minimize(x, label):
    global DPS
    D0 = DPS; hg = mp.mpf(10)**(-(D0//3)); hc = mp.mpf(10)**(-(D0//4)); thr = mp.mpf(10)**(-(D0//2-5))
    Pb, _, _, V = pinv_info(jac(x), 1e-12, 1e-11)
    if not len(V): return x, "なし"
    if len(V) > MAXK_NEWTON:
        try: return minimize_sd(x, label, Pb, V)
        except Saddle: return x, "鞍" + "点"
        except ArithmeticError: print(f"  {label}：射影が収束しない（特異点）→ 族の上の最小化はしない"); return x, "特異点"
    if MINC.get("k") != len(V): MINC.clear(); MINC.update(k=len(V), Vm=[[mp.mpf(float(t)) for t in v] for v in V])
    k = MINC["k"]; Vm = MINC["Vm"]
    def proj(base, coef, P):
        y = list(base)
        for j, cj in coef:
            if cj: y = [yi + cj*vi for yi, vi in zip(y, Vm[j])]
        z, r = solve(y, "", quiet=True, P0=P)
        if r > mp.mpf(10)**(-DPS): raise ArithmeticError
        return z
    def grad(x, P): return [(proj(x, [(j, hg)], P)[0] - proj(x, [(j, -hg)], P)[0])/(2*hg) for j in range(k)]
    def along(x, d, t, P): return proj(x, [(j, t*mp.mpf(float(d[j]))) for j in range(k)], P)
    def hess(x, P):
        global DPS
        DPS = 45; mp.mp.dps = 65; h = mp.mpf("1e-11")
        try:
            S0 = proj(x, [], P)[0]; Sp = [proj(x, [(j, h)], P)[0] for j in range(k)]; Sm = [proj(x, [(j, -h)], P)[0] for j in range(k)]
            Hm = np.zeros((k, k))
            for j in range(k):
                Hm[j, j] = float((Sp[j] + Sm[j] - 2*S0)/h**2)
                for l in range(j+1, k):
                    Hm[j, l] = Hm[l, j] = float((proj(x, [(j, h), (l, h)], P)[0] - proj(x, [(j, h), (l, -h)], P)[0]
                                                - proj(x, [(j, -h), (l, h)], P)[0] + proj(x, [(j, -h), (l, -h)], P)[0])/(4*h*h))
        finally: DPS = D0; mp.mp.dps = D0 + 20
        ev, U = np.linalg.eigh(Hm); scale = max(1.0, float(np.abs(ev).max())); negs = []
        for i in range(k):
            if ev[i] >= -1e-14*scale: continue
            Spl, Smi = along(x, U[:, i], hc, P)[0], along(x, U[:, i], -hc, P)[0]
            cv = (Spl + Smi - 2*proj(x, [], P)[0])/hc**2
            negs.append((float(ev[i]), float(cv)))
            if cv < -1e-9*scale: MINC.setdefault("negdirs", []).append(U[:, i].copy())   # 最後の点で測り直す向き
            Hm = Hm + (max(float(cv), 0.0) - ev[i])*np.outer(U[:, i], U[:, i])          # 負は平らな向きとして扱う
        if negs: print(f"  {label}：ヘッセ行列の負の固有値 {len(negs)} 個を高い桁で測り直した（"
                       + "、".join(f"{a:.1e}→{b:.1e}" for a, b in negs) + "）。大きさの 1e-9 倍より負のものは最小化の後の点で測り直す")
        ev = np.linalg.eigvalsh(Hm); pos = ev[ev > 1e-9*scale]
        MINC.update(scale=scale, H=Hm, Hp=np.linalg.pinv(Hm, rcond=1e-9), cmin=float(pos.min()) if len(pos) else 1.0, ev=ev,
                    negs=MINC.get("negs", []) + negs, nhess=MINC.get("nhess", 0) + 1)
        print(f"  {label}：核 {k} 本、ヘッセ行列の固有値 {np.array2string(np.sort(ev), precision=2, max_line_width=300)}", flush=True)
    try:
        P = Pb; g = grad(x, P); gn = max(abs(t) for t in g)
        if gn < thr: return x, "なし"
        if "H" not in MINC: hess(x, P)
        hist = []; fresh = False; thr2 = mp.mpf(10)**(-(2*D0//3-5))   # 下がる限り 10^-(2DPS/3 - 5) まで続ける（1e-55 で止めると 勾配² / 曲率 で桁が 1〜12 減った）
        for it in range(MIN_ITERS + 1):
            if it:
                g = grad(x, P); gn = max(abs(t) for t in g)
                if not fresh and gn > hist[-1]*mp.mpf("1e-8" if k <= 6 else "1e-4") and gn >= thr:   # (4) H を今の点で作り直す（核が小さいと H が安いので早めに）
                    fresh = True; P = pinv_info(jac(x), 1e-12)[0]; hess(x, P); g = grad(x, P); gn = max(abs(t) for t in g)
            hist.append(gn)
            if gn < thr2: break
            if it == MIN_ITERS or (len(hist) > 3 and hist[-1] > hist[-3]*mp.mpf("0.1")): break
            Hm, Hp = MINC["H"], MINC["Hp"]
            gf = np.array([float(t/gn) for t in g]); c = -(Hp @ gf)
            x = proj(x, [(j, gn*mp.mpf(float(c[j]))) for j in range(k)], P)
            rest = gf - Hm @ (Hp @ gf)                   # H⁺ で消える向きの勾配
            if np.linalg.norm(rest) > 1e-6*np.linalg.norm(gf):
                d = rest/np.linalg.norm(rest)
                Spl, Smi = along(x, d, hg, P)[0], along(x, d, -hg, P)[0]
                sl, cv = (Spl - Smi)/(2*hg), (Spl + Smi - 2*x[0])/hg**2
                if cv > 0: x = along(x, d, -sl/cv, P)
            print(f"  {label}：族の上で最小化 {it+1}（勾配 {mp.nstr(gn, 2)}）S = {mp.nstr(x[0], 40)}", flush=True)
        mn = "済" if gn < thr else "打ち切り"
        negchk = []
        for u in MINC.get("negdirs", []):                # 勾配が 0 になった点で、負の曲率が出た向きを測り直す（最小点から外れた点では平らな向きの曲率が負に出る）
            cv = (along(x, u, hc, P)[0] + along(x, u, -hc, P)[0] - 2*proj(x, [], P)[0])/hc**2
            ok_ = cv >= -1e-9*MINC["scale"]
            print(f"  {label}：最小化の後の点で負の曲率の向きを測り直して {mp.nstr(cv, 3)} → {'見かけ' if ok_ else '等式の上の鞍点（力のかからない接触の錐は見ていない、CF31）'}")
            negchk.append(mp.nstr(cv, 3))
            if not ok_: MINFO[label] = dict(kernel=k, hess_neg=MINC["negs"], status="鞍点", curv_after=mp.nstr(cv, 3)); raise Saddle
        cmin = MINC["cmin"]; gerr = gn**2/mp.mpf(cmin)
        if mn == "打ち切り": print(f"  {label}：族の上の最小化を打ち切った（{len(hist)-1} 回、勾配 {mp.nstr(gn, 3)}、S の誤差の見積もり {mp.nstr(gerr, 3)}）")
        else: print(f"  {label}：族の上の最小化 済（{len(hist)-1} 回、勾配 {mp.nstr(gn, 3)}）", flush=True)
        MINFO[label] = dict(kernel=k, hess_eig_min=float(MINC["ev"].min()), hess_pos_min=cmin, hess_neg=MINC["negs"], hess_builds=MINC["nhess"],
                            iters=len(hist)-1, grad=mp.nstr(gn, 3), grad_err=mp.nstr(gerr, 3), status=mn, neg_after=negchk)
        return x, mn
    except Saddle: return x, "鞍点"
    except ArithmeticError:
        DPS = D0; mp.mp.dps = D0 + 20
        print(f"  {label}：射影が収束しない（特異点）→ 族の上の最小化はしない"); MINFO[label] = dict(kernel=k, status="特異点"); return x, "特異点"

J0 = jac(x0); _, rank, sv, ker = pinv_info(J0)
sdep = float(np.abs(ker[:, 0]).max()) if len(ker) else 0.0
print(f"式 {len(eqs)} 本・変数 {NV} 個：階数 {rank}、核の次元 {len(ker)}、核の S 成分の最大 {sdep:.1e}"
      + (f"（特異値の切れ目 {sv[rank-1]:.1e} → {sv[rank]:.1e}）" if rank < len(sv) else ""))
out = dict(record=rid, piece=PIECE, container=CONT, n=n, s0=S0, tol=TOL, contacts=kinds, equations=len(eqs),
           variables=NV, rank=rank, kernel=len(ker), kernel_s_component=sdep)
ALL = list(eqs); ROWS = list(range(len(ALL))); EXACT = mp.mpf(10)**(-DPS)

def full_resid(x):
    use_rows(range(len(ALL))); r = max(abs(t) for t in resid(x)); use_rows(ROWS); return r
# CF22（2026-11-22）：全部の式で解いて残差が 1e-18 と 10^-DPS の間で止まったら、解いた点のヤコビ行列で独立な式 R を選んで解き直す。
# 解いた点で階数が下がる配置（立方体 n = 69 は出発点の近くで 470、解いた点で 461）では、倍精度の擬似逆行列がその向きを扱えず
# 残差が 1e-27 で止まり、s が 16 桁どまりだった（CF21）。R は解いた点で行が独立なので、R だけの反復改良は 10^-DPS まで下がる。
# 受け入れるのは、R で解いた点と、出発点を 1e-9 ずらして R で解いた点の S が 10^-(DPS-10) で一致し（S が R の解の集合の上で一定。
# 全部の式の解はその集合に入るので、S は同じ）、R に入れなかった式の残差が元の残差の 1000 倍を超えないときだけ。
# 族の上の S の最小点が特異点の配置（n = 29）では、R の解の集合の上で S が変わるのでずらした差が大きく、受け入れずに元のやり方へ戻る
RROWS = None                                           # 最初の解で受け入れた R（ずらした解き直しでも同じ R を使う。ずらした点で選び直すと、
def resolve_indep(x, res, label):                      #   残差 1e-20 で止まった点の 466 本になり、収束しなかった：立方体 n = 69）
    global RROWS
    rows = RROWS or indep_rows(jac(x))
    if len(rows) == len(ALL): return x, res, None
    use_rows(rows)
    x1, r1 = solve(x, "", quiet=True)
    rg = random.Random(2)
    x2, r2 = solve([t + mp.mpf(rg.gauss(0, 1e-9)) for t in x], "", quiet=True)
    use_rows(range(len(ALL))); rest = max(abs(t) for t in resid(x1))
    d = abs(x2[0] - x1[0])
    ok = r1 <= EXACT and r2 <= EXACT and d <= EXACT*mp.mpf(10)**10 and rest <= 1000*res
    print(f"  {label}：残差 {mp.nstr(res, 3)} で止まった → 解いた点で独立な式 {len(rows)} 本（全 {len(ALL)} 本）で解き直す："
          f"残差 {mp.nstr(r1, 3)}、ずらした差 {mp.nstr(d, 3)}（残差 {mp.nstr(r2, 3)}）、入れなかった式の残差 {mp.nstr(rest, 3)}"
          f" → {'受け入れる' if ok else '受け入れない（元の解のまま）'}", flush=True)
    info = dict(rows=len(rows), resid_rows=mp.nstr(r1, 3), shift_diff=mp.nstr(d, 3), resid_rest=mp.nstr(rest, 3),
                resid_before=mp.nstr(res, 3), accepted=bool(ok))
    if ok and RROWS is None: RROWS = rows
    return (x1, r1, info) if ok else (x, res, info)
INDEP = {}
def main_pass(xs, label):
    """全部の式で解く → 核と S 成分 → 族の上で最小化。(x, 残差, 最小化, S 成分, 階数, 核の次元)
    最小化（射影の繰り返しで時間の大半を使う）だけは、解いた点のヤコビ行列で選んだ独立な式で行い、最後に全部の式で確かめる。
    出発点（余裕つきの配置）で選ぶと、勾配がたまたまそろう式を落として別の点に収束した（立方体→正十二面体 n = 44 で 1.2e-7、n = 29 で 3.7e-29）"""
    global ROWS
    ROWS = list(range(len(ALL))); use_rows(ROWS)
    x, res = solve(xs, label); mn = "なし"; sdep = 1.0; rank1 = nker = None
    viaR = False
    if EXACT < res < mp.mpf("1e-18"):
        x, res, info = resolve_indep(x, res, label)
        if info: INDEP[label] = info; viaR = info["accepted"]
    if res < mp.mpf("1e-18"):
        J1 = jac(x); _, rank1, sv1, ker1 = pinv_info(J1, 1e-11); nker = len(ker1)
        sdep = float(np.abs(ker1[:, 0]).max()) if nker else 0.0
        print(f"{label}：解いた点で階数 {rank1}、核の次元 {nker}（特異値 {sv1[rank1-1]:.1e} 以下を 0 とみなす）、核の S 成分の最大 {sdep:.1e}")
        if viaR: sdep = 0.0; print(f"  {label}：S は独立な式の解の集合の上で一定なので、族の上の最小化はしない（S 成分は 0 とみなす）")
        elif sdep < 1e-6 and nker and res <= EXACT:
            rows = indep_rows(J1)
            if len(rows) < 0.8*len(ALL):
                ROWS = rows; use_rows(ROWS); print(f"  {label}：族の上の最小化は独立な式 {len(ROWS)} 本（全 {len(ALL)} 本）で")
            y, mn = minimize(x, label)
            if len(ROWS) < len(ALL):
                rf = full_resid(y)
                if rf > EXACT*mp.mpf(10)**10:
                    print(f"  {label}：落とした式の残差 {mp.nstr(rf, 3)} → 最小化を全部の式でやり直す")
                    ROWS = list(range(len(ALL))); use_rows(ROWS); y, mn = minimize(x, label)
            x = y
            if mn in ("済", "打ち切り"): sdep = 0.0   # 最小化した後は勾配が 0（最小化の前の値で判定して、正四面体 n = 6 を「決まらない」としていた）。打ち切りは残った勾配を桁数に入れる
    ROWS = list(range(len(ALL))); use_rows(ROWS)
    return x, res, mn, sdep, rank1, nker, True
x, res, mn, sdep, rank1, nker, _ = main_pass(x0, "解く")
ok = res < mp.mpf("1e-18")                            # これより大きく止まったら、接触の組が矛盾している（n = 14 は 5.7e-23 で止まる）
if ok: out.update(rank=rank1, kernel=nker, kernel_s_component=sdep)
determined = ok and sdep < 1e-8 and mn != "鞍点"
out.update(converged=bool(ok), residual=mp.nstr(res, 3), determined=determined, minimize=mn, quick=args.quick)
if MINFO: out.update(minimize_info=MINFO)           # CF26：族の上の最小化（ニュートン法）の様子
if INDEP: out.update(indep_resolve=INDEP)            # CF22：独立な式での解き直し（受け入れたときは residual が R の残差）
if ok and not determined:
    print("→ S は拾った接触だけでは決まらない（接触を保ったまま S を変えられる）")
DIG = 0
if determined and args.quick:                          # ふるい分け：解き直しをせず、残差から桁数を決める
    DIG = int(-mp.log10(max(res, EXACT))) - 3; determined = DIG >= 15
    out.update(digits=DIG, s=mp.nstr(x[0], DIG), determined=determined)
    print(f"S（ふるい分け、{DIG} 桁）= {mp.nstr(x[0], min(DIG, 60))}")
elif determined:
    # 出発点を 1e-9 ずらして解き直す（族があれば同じく最小化）。同じ S に戻れば、その桁まで信頼できる
    random.seed(1)
    x2, res2, *_ , good2 = main_pass([float(t) + random.gauss(0, 1e-9) for t in x0], "ずらして解く")
    diff = x2[0] - x[0]; floor = max(res, EXACT)
    print(f"ずらした出発点からの S との差: {mp.nstr(diff, 3)}（残差 {mp.nstr(res2, 3)}）")
    if res2 < mp.mpf("1e-18") and diff < -10*max(floor, res2, mp.mpf(10)**(-DPS+20)):
        print("→ ずらした方が S が小さい：最初の解は最小点ではない"); determined = False
    else:
        # 最初の解が特異点で止まり、ずらした解が族の上の別の点（S が大きい）に収束したときは、止まった残差から桁数を決める
        fam = mn == "特異点" or (res > EXACT and res2 < mp.mpf("1e-18") and diff > 10*max(floor, res2))
        if fam: print("→ 族の最小点が特異点：止まった残差から桁数を決める")
        err = floor if fam else max(floor, res2, abs(diff))
        gerr = max([mp.mpf(v["grad_err"]) for v in MINFO.values() if "grad_err" in v] or [0])   # CF26：族の上の最小化で残った勾配から
        if not fam and gerr > err: err = gerr; print(f"→ 族の上の最小化で残った勾配から S の誤差 {mp.nstr(gerr, 3)}")
        DIG = int(-mp.log10(err)) - 3; determined = DIG >= 15
        out.update(recheck_diff=mp.nstr(diff, 3), family=bool(fam), digits=DIG, s=mp.nstr(x[0], DIG))
        print(f"S の信頼できる桁数 {DIG}：S = {mp.nstr(x[0], min(DIG, 60))}" + ("…" if DIG > 60 else ""))
    out.update(determined=determined)

# ---------- 5. 多項式と閉じた式 ----------
# 受け入れの検査（CF18・CF19、2026-11-21。data/newsolids/tools/algebraic3d_ns.py の 5 節と同じ）：findpoly は許容誤差の内で関係を返すので、
# s が 15〜26 桁の件で係数 1 桁の偽の多項式（9〜20 次）を返していた（区分 C の 16 件。data/closed_forms_galois/README.md の CF11・CF18）。
# 受け入れるのは、多項式の根が S と DIG−2 桁以上一致し、かつ偶然の一致の目安 log10 E = (d+1)·log10(2H+1) − 一致桁 < −10 のときだけ
def poly_accept(p, Sfull, dig):
    d = len(p) - 1; Hh = max(abs(int(c)) for c in p)
    with mp.workdps(dig + 30):
        s0 = mp.mpf(Sfull); r = s0
        for _ in range(60):                            # S から始めたニュートン法で最も近い根へ（S が根に近いことは findpoly が保証）
            dp = mp.polyval([c*(d-i) for i, c in enumerate(p[:-1])], r)
            if dp == 0: break
            st = mp.polyval(p, r) / dp; r -= st
            if abs(st) < mp.mpf(10)**(-dig-20) * abs(s0): break
        err = abs(r - s0) / abs(s0)
        agree = dig if err == 0 else min(dig, int(-mp.log10(err)))
    log10E = (d+1)*math.log10(2*Hh+1) - agree
    return agree >= dig - 2 and log10E < -10, agree, log10E
if determined:
    Sfull = +x[0]; mp.mp.dps = DIG; S = +x[0]; poly = None; tried = 0; rejected = []
    for deg in range(1, args.maxdeg+1):
        maxc = int(mp.mpf(10)**min(30, int(0.75*DIG)//(deg+1)))   # 係数の桁 × (次数 + 1) を桁数の 3/4 までに（偽の関係を避ける）
        if maxc < 10: break
        tried = deg; p = mp.findpoly(S, deg, maxcoeff=maxc, maxsteps=20000)
        if p:
            acc, agree, log10E = poly_accept([int(c) for c in p], Sfull, DIG)
            mp.mp.dps = DIG
            if acc: poly = p; out["poly_check"] = {"agree_digits": agree, "log10E": round(log10E, 1)}; break
            rejected.append({"deg": len(p)-1, "agree_digits": agree, "log10E": round(log10E, 1)})
            print(f"  次数 {len(p)-1} の関係は退けた（根と S の一致 {agree} 桁／信頼できる桁 {DIG}、log10 E = {log10E:.1f}）")
    if rejected: out["poly_rejected"] = rejected
    if poly:
        if poly[0] < 0: poly = [-c for c in poly]
        print(f"多項式（次数 {len(poly)-1}、高い次数から）: {poly}"); out["poly"] = poly
        if len(poly)-1 <= 4:
            import sympy as sp
            t = sp.Symbol("x"); rts = sp.Poly(poly, t).all_roots() if len(poly)-1 == 1 else sp.roots(sp.Poly(poly, t), multiple=True)
            rts = [r for r in rts if abs(complex(sp.N(r, 30)).imag) < 1e-20] or rts
            r = min(rts, key=lambda r: abs(complex(sp.N(r, 30)) - float(S)))
            cf = sp.nsimplify(sp.radsimp(sp.simplify(r))); cf = cf if sp.count_ops(cf) <= sp.count_ops(r) else r
            out["closed_form"] = re.sub(r"√\((\d+)\)", r"√\1", str(cf).replace("sqrt", "√")); print(f"閉じた式: {out['closed_form']}")
        elif len(poly)-1 <= 16:                            # 5 次以上は √ を足した体で割って根号の式を試す（radicalize.py、11-12）
            try:
                _d = os.path.dirname(os.path.abspath(__file__))
                while not os.path.exists(os.path.join(_d, "radicalize.py")) and os.path.dirname(_d) != _d: _d = os.path.dirname(_d)
                sys.path.insert(0, _d); from radicalize import radical_high
                cf5 = radical_high(poly, S)[1]
                if cf5: out["closed_form"] = cf5; out["closed_form_method"] = "radicalize"; print(f"閉じた式（radicalize）: {cf5}")
            except Exception as ex: print(f"radicalize 失敗: {ex}")
    else:
        print(f"次数 {tried} までの多項式は見つからなかった（{DIG} 桁で探せる範囲。係数の上限は次数とともに下がる）")
        out["poly_searched_degree"] = tried
OUTDIR = args.outdir or os.path.join(PP, "closed_forms")
os.makedirs(OUTDIR, exist_ok=True)
json.dump(out, open(os.path.join(OUTDIR, rid + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
