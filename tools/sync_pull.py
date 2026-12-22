# -*- coding: utf-8 -*-
"""下载：先从 Gitee 拉取，再从 GitHub 拉取，两端合并到当前分支。

用法：
    python tools/sync_pull.py               # 拉取并合并
    python tools/sync_pull.py --ff-only     # 只做快进合并（更安全）
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTES = (("Gitee", "origin"), ("GitHub", "github"))


def run(args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def out(p):
    return ((p.stdout or "") + (p.stderr or "")).strip()


def git(*args):
    return run(["git"] + list(args))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff-only", action="store_true", help="只允许快进合并")
    args = ap.parse_args()

    if git("rev-parse", "--git-dir").returncode != 0:
        sys.exit("当前目录不是 Git 仓库")

    branch = out(git("rev-parse", "--abbrev-ref", "HEAD")) or "main"
    print("=" * 62)
    print("  下载：先 Gitee，后 GitHub   （分支 %s）" % branch)
    print("=" * 62)

    dirty = out(git("status", "--porcelain"))
    if dirty:
        print("工作区有未提交的改动：")
        print(dirty)
        print("请先提交（上传.bat）或暂存后再试，否则合并可能失败。")

    results = []
    for label, remote in REMOTES:
        print("")
        print("---- 拉取 %s (%s) ----" % (label, remote))
        p = git("fetch", remote, "--prune")
        if p.returncode != 0:
            print("[失败] fetch %s" % remote)
            print(out(p))
            results.append((label, False))
            continue
        ref = "%s/%s" % (remote, branch)
        p = git("merge", "--ff-only", ref) if args.ff_only else git("merge", ref, "-m", "merge %s/%s" % (remote, branch))
        if p.returncode != 0:
            print("[提示] 自动合并 %s 有冲突，已中止：" % ref)
            print(out(p))
            print("      手动处理：git status  然后 git merge --abort")
            results.append((label, False))
            continue
        print("[成功] 已合并 %s" % ref)
        results.append((label, True))

    print("")
    print("=" * 62)
    for label, ok in results:
        print("  %-8s %s" % (label, "成功" if ok else "失败"))
    print("=" * 62)
    print("当前 HEAD: %s" % out(git("rev-parse", "--short", "HEAD")))
    print("最近提交: %s" % out(git("log", "-1", "--oneline")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
