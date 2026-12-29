#!/usr/bin/env python3
"""세대 코드 공용 — expected_outputs.txt 와 run_info.json 을 한 곳에서 쓴다 (2026-12-15, 세대마다 복사하던 코드).
check_generation.py 규칙 3 · 4와 dl_check.py G1(device · torch)이 보는 키를 여기서 채운다.
쓰는 법(세대 스크립트 안):
    import sys; sys.path.insert(0, "<checks 폴더>")
    from runinfo import start, finish
    EXPECTED = ["01_primary.csv", "figures/F1.png"]          # run_info.json · expected_outputs.txt 는 적지 않아도 된다
    start(OUT, EXPECTED)                                      # OUT이 이미 있으면 멈춘다(기존 결과를 덮어쓰지 않는다) · 목록을 먼저 쓴다
    ...분석...
    finish(OUT, "g24", seed=SEED, inputs=[raw1, raw2], packages=["numpy", "pandas"], plan="analysis_plan.md v0.3", pretrained="없음")
finish는 목록의 파일이 하나라도 없으면 멈춘다. torch를 이미 불러온 스크립트면 torch 버전 · device를 함께 적는다(직접 불러오지는 않는다).
사전 학습 모델 ID · 라이선스(pretrained), 같은 시드 재실행 차이(seed_rerun_diff)처럼 코드만 아는 값은 **extra로 넘긴다.
새 세대부터 쓴다 — 기존 세대의 코드와 결과는 고치지 않는다.
점검: python checks/runinfo.py --selftest
"""
import datetime, hashlib, json, os, platform, sys
from importlib import metadata

FIXED = ["run_info.json", "expected_outputs.txt"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def start(out, expected):
    if os.path.exists(out):
        raise FileExistsError(f"결과 폴더가 이미 있다: {out} — 기존 세대는 고치지 않는다. 새 세대 이름으로 만든다")
    os.makedirs(out)
    names = FIXED[:1] + [e for e in expected if e not in FIXED]
    for n in names:
        os.makedirs(os.path.dirname(os.path.join(out, n)), exist_ok=True)
    with open(os.path.join(out, "expected_outputs.txt"), "w", encoding="utf-8") as f:
        f.write("# 정본 산출물\n" + "\n".join(names) + "\n")
    return names


def finish(out, generation, seed, inputs, packages=(), **extra):
    info = {"generation": generation, "run_at": datetime.datetime.now().isoformat(timespec="seconds"), "seed": seed,
            "inputs_sha256": {os.path.basename(p): sha256(p) for p in inputs},
            "python": platform.python_version(), "packages": {p: metadata.version(p) for p in packages}}
    torch = sys.modules.get("torch")
    if torch is not None:
        info["torch"] = torch.__version__
        info["device"] = f"cuda: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "cpu"
    info.update(extra)
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(out, "expected_outputs.txt"), encoding="utf-8") as f:
        names = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    missing = [n for n in names if not os.path.exists(os.path.join(out, n))]
    if missing:
        raise FileNotFoundError(f"expected_outputs.txt의 {len(missing)}개가 없다: {', '.join(missing[:10])}")
    return info


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        out, raw = os.path.join(t, "results_g9"), os.path.join(t, "raw.csv")
        open(raw, "wb").write(b"a,b\n1,2\n")
        start(out, ["a.csv", "figures/F1.png", "run_info.json"])
        try:
            start(out, []); raise AssertionError("덮어쓰기를 막지 못함")
        except FileExistsError:
            pass
        open(os.path.join(out, "a.csv"), "w").write("term,n\nx,1\n")
        try:
            finish(out, "g9", 1, [raw]); raise AssertionError("빠진 산출물을 잡지 못함")
        except FileNotFoundError as e:
            assert "F1.png" in str(e)
        open(os.path.join(out, "figures", "F1.png"), "w").write("x")
        info = finish(out, "g9", {"split": 1}, [raw], pretrained="없음")
        d = json.load(open(os.path.join(out, "run_info.json"), encoding="utf-8"))
        assert d["inputs_sha256"]["raw.csv"] == hashlib.sha256(b"a,b\n1,2\n").hexdigest() and d["pretrained"] == "없음" and d["seed"] == {"split": 1}, d
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from check_generation import check                                   # 이 파일이 쓴 폴더가 실제 판정(규칙 3 · 4)을 통과하는지
        p = os.path.join(t, "projects", "demo"); os.makedirs(p); os.rename(out, os.path.join(p, "results_g9"))
        open(os.path.join(p, "analysis_plan.md"), "w", encoding="utf-8").write("## 승인 표\n| 세대 | 승인 1 | 승인 2 | 산출물 검사 |\n|---|---|---|---|\n| g9 | ✅ 2026-12-01 | 대기 | 검사 |\n")
        open(os.path.join(p, "results_manifest.md"), "w", encoding="utf-8").write("g9\n")
        assert check("demo", "g9", t)[0] == [], check("demo", "g9", t)
    print("runinfo selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    selftest() if "--selftest" in sys.argv else print(__doc__)
