# -*- coding: utf-8 -*-
"""上传：先把本地改动提交，然后优先同步到 Gitee，再同步到 GitHub。

用法：
    python tools/sync_push.py                 # 交互式输入提交说明
    python tools/sync_push.py -m "说明"        # 指定提交说明
    python tools/sync_push.py --no-commit     # 只推送，不提交
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITEE = "origin"
GITHUB = "github"
MIRROR_BRANCH = "master"   # 两个平台的默认分支 master，与主分支保持一致


def run(args, check=False):
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        sys.exit("命令失败：%s\n%s" % (" ".join(args), out(p)))
    return p


def out(p):
    return ((p.stdout or "") + (p.stderr or "")).strip()


def git(*args, **kw):
    return run(["git"] + list(args), **kw)


def current_branch():
    p = git("rev-parse", "--abbrev-ref", "HEAD")
    br = out(p)
    return br if p.returncode == 0 and br and br != "HEAD" else "main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--message", default=None, help="提交说明")
    ap.add_argument("--no-commit", action="store_true", help="不提交，只推送")
    ap.add_argument("--branch", default=None, help="指定分支，默认当前分支")
    args = ap.parse_args()

    branch = args.branch or current_branch()
    print("=" * 62)
    print("  上传：优先 Gitee，其次 GitHub   （分支 %s）" % branch)
    print("=" * 62)

    if git("rev-parse", "--git-dir").returncode != 0:
        sys.exit("当前目录不是 Git 仓库")

    git("add", "-A")
    has_staged = git("diff", "--cached", "--quiet").returncode != 0

    if not args.no_commit and has_staged:
        msg = args.message
        if msg is None:
            try:
                msg = input("请输入本次更新说明（直接回车用默认）: ").strip()
            except EOFError:
                msg = ""
        if not msg:
            msg = "更新 %s" % subprocess.run(["cmd", "/c", "echo", "%DATE% %TIME%"],
                                          capture_output=True, text=True).stdout.strip()
        p = git("commit", "-m", msg)
        if p.returncode != 0:
            sys.exit("提交失败：\n%s" % out(p))
        print("[提交] %s" % msg)
    elif not args.no_commit:
        print("[提交] 没有需要提交的改动，跳过")
    else:
        print("[提交] 按要求跳过提交")

    results = []
    for label, remote in (("Gitee", GITEE), ("GitHub", GITHUB)):
        print("")
        print("---- 推送 %s (%s) ----" % (label, remote))
        ok = True
        p = git("push", remote, branch)
        if p.returncode != 0:
            print("[失败] 推送 %s/%s" % (remote, branch))
            print(out(p))
            ok = False
        else:
            print("[成功] %s/%s" % (remote, branch))
        p = git("push", remote, "%s:%s" % (branch, MIRROR_BRANCH))
        if p.returncode != 0:
            print("[提示] %s/%s 未同步（不影响主分支）" % (remote, MIRROR_BRANCH))
        else:
            print("[成功] %s/%s" % (remote, MIRROR_BRANCH))
        results.append((label, ok))

    print("")
    print("=" * 62)
    for label, ok in results:
        print("  %-8s %s" % (label, "成功" if ok else "失败"))
    print("=" * 62)
    if any(not ok for _, ok in results):
        print("提示：失败的一端通常是网络/代理/凭据问题，可单独重试：")
        print("      git push origin %s    (Gitee)" % branch)
        print("      git push github %s    (GitHub)" % branch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
