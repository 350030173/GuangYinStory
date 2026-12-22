# -*- coding: utf-8 -*-
"""发布发行版：把 dist_single/GuangYinStory.exe 发布到 GitHub 与 Gitee 的 Release。

平台限制与策略：
  * GitHub Release 资产上限 2 GiB，免费且不占 LFS 配额 -> 直接上传原文件。
  * Gitee 发行版单附件上限 100 MB、仓库附件总量 1 GB -> 拆成 .001/.002 分卷上传。

令牌放在同目录 release_token.txt，或用环境变量 GITEE_TOKEN / GITHUB_TOKEN：
  * Gitee : https://gitee.com/profile/personal_access_tokens  勾选 projects 权限
  * GitHub: https://github.com/settings/tokens               勾选 repo 权限

用法：
    python tools/publish_release.py --version v1.0.0
    python tools/publish_release.py --version v1.0.0 --skip-gitee
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITEE_OWNER = "wesleyxu123"
GITEE_REPO = "guang-yin-story"
GITHUB_OWNER = "350030173"
GITHUB_REPO = "GuangYinStory"
CHUNK = 99 * 1024 * 1024
EXE = os.path.join(ROOT, "dist_single", "GuangYinStory.exe")
TOKEN_FILE = os.path.join(ROOT, "release_token.txt")


def read_tokens():
    tok = {}
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                tok[k.strip()] = v.strip()
    for k in ("GITEE_TOKEN", "GITHUB_TOKEN"):
        env = os.environ.get(k)
        if env:
            tok[k] = env
    return tok


def http(url, data=None, headers=None, method=None, timeout=900):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return 0, str(e).encode("utf-8", "replace")


def json_http(url, payload=None, headers=None, method=None):
    h = {"User-Agent": "guangyin-release/1.0", "Accept": "application/json"}
    h.update(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        h["Content-Type"] = "application/json"
    st, body = http(url, data=data, headers=h, method=method)
    try:
        return st, json.loads(body.decode("utf-8"))
    except Exception:
        return st, body.decode("utf-8", "replace")


def upload_multipart(url, fields, filepath):
    boundary = "----guangyin%s" % int(time.time() * 1000)
    h = {"User-Agent": "guangyin-release/1.0"}
    h["Content-Type"] = "multipart/form-data; boundary=%s" % boundary
    parts = []
    for k, v in fields.items():
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                      % (boundary, k, v)).encode("utf-8"))
    fname = os.path.basename(filepath)
    parts.append(("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
                  % (boundary, fname)).encode("utf-8"))
    parts.append(b"Content-Type: application/octet-stream\r\n\r\n")
    body = b"".join(parts)
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            body += chunk
    body += ("\r\n--%s--\r\n" % boundary).encode("utf-8")
    return http(url, data=body, headers=h, method="POST")


def split_exe(src, outdir):
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    total = os.path.getsize(src)
    n = max(1, int(math.ceil(total / float(CHUNK))))
    parts = []
    with open(src, "rb") as f:
        for i in range(n):
            data = f.read(CHUNK)
            if not data:
                break
            p = os.path.join(outdir, "GuangYinStory.exe.%03d" % (i + 1))
            with open(p, "wb") as o:
                o.write(data)
            parts.append(p)
    return parts


def publish_github(token, tag, name, body, assets):
    api = "https://api.github.com/repos/%s/%s" % (GITHUB_OWNER, GITHUB_REPO)
    st, rel = json_http(api + "/releases",
                        {"tag_name": tag, "name": name, "body": body,
                         "draft": False, "prerelease": False},
                        headers={"Authorization": "Bearer " + token})
    if st not in (200, 201):
        print("[GitHub] 创建 Release 失败 HTTP %s: %s" % (st, rel))
        return False
    upload_url = rel.get("upload_url", "").split("{")[0]
    print("[GitHub] Release 已创建: %s" % rel.get("html_url", ""))
    for path in assets:
        fname = os.path.basename(path)
        url = upload_url + "?name=" + urllib.parse.quote(fname)
        print("[GitHub] 上传 %s ..." % fname)
        with open(path, "rb") as fh:
            st, body_out = http(url, data=fh.read(),
                                headers={"Authorization": "Bearer " + token,
                                         "Content-Type": "application/octet-stream"},
                                method="POST")
        if st not in (200, 201):
            print("[GitHub] 上传失败 HTTP %s: %s" % (st, body_out[:300]))
            return False
        print("[GitHub]   完成 %s" % fname)
    return True


def publish_gitee(token, tag, name, body, parts):
    api = "https://gitee.com/api/v5/repos/%s/%s" % (GITEE_OWNER, GITEE_REPO)
    st, rel = json_http(api + "/releases",
                        {"access_token": token, "tag_name": tag, "name": name,
                         "body": body, "target_commitish": "main",
                         "prerelease": False},
                        headers={"Authorization": "Bearer " + token})
    if st != 200 or not isinstance(rel, dict) or "id" not in rel:
        print("[Gitee] 创建 Release 失败 HTTP %s: %s" % (st, rel))
        return False
    rid = rel["id"]
    print("[Gitee] Release 已创建 id=%s" % rid)
    for p in parts:
        fname = os.path.basename(p)
        print("[Gitee] 上传 %s ..." % fname)
        st, body_out = upload_multipart(api + "/releases/%s/attach_files" % rid,
                                        {"access_token": token}, p)
        if st not in (200, 201):
            print("[Gitee] 上传失败 HTTP %s: %s" % (st, body_out[:300]))
            return False
        print("[Gitee]   完成 %s" % fname)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="版本标签，如 v1.0.0")
    ap.add_argument("--skip-github", action="store_true")
    ap.add_argument("--skip-gitee", action="store_true")
    ap.add_argument("--note", default="", help="发行说明")
    args = ap.parse_args()

    tag = args.version if args.version.startswith("v") else "v" + args.version

    if not os.path.exists(EXE):
        sys.exit("找不到 %s\n请先双击 build.bat 打包。" % EXE)

    print("=" * 62)
    print("  发布发行版 %s   （exe %.1f MB）" % (tag, os.path.getsize(EXE) / 1024.0 / 1024.0))
    print("=" * 62)

    tok = read_tokens()
    need_gh = not args.skip_github
    need_gitee = not args.skip_gitee
    if (need_gh and not tok.get("GITHUB_TOKEN")) or (need_gitee and not tok.get("GITEE_TOKEN")):
        print("缺少令牌。")
        print("  Gitee : https://gitee.com/profile/personal_access_tokens  （勾选 projects）")
        print("  GitHub: https://github.com/settings/tokens               （勾选 repo）")
        print("把令牌写进 %s，格式：" % TOKEN_FILE)
        print("  GITEE_TOKEN=xxxx")
        print("  GITHUB_TOKEN=xxxx")
        sys.exit(1)

    for remote in ("origin", "github"):
        p = subprocess.run(["git", "push", remote, tag], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode != 0:
            print("推送标签 %s 到 %s 失败：%s" % (tag, remote, (p.stderr or "").strip()))

    note = args.note or ("%s 单文件版。\n\nWindows 桌面应用：从一堆照片里找出同一个人从小到大的照片，合成成长视频。\n" % tag)
    gitee_note = note + "\n\n注意：本平台发行版单附件上限 100MB，exe 已拆为 .001/.002 分卷。\n合并方法（Windows 命令行，进入附件所在目录）：\n    copy /b GuangYinStory.exe.001+GuangYinStory.exe.002 GuangYinStory.exe\n"

    ok = True
    if need_gh:
        print("")
        print("---- GitHub ----")
        ok = publish_github(tok["GITHUB_TOKEN"], tag, tag, note, [EXE]) and ok
    if need_gitee:
        print("")
        print("---- Gitee ----")
        parts = split_exe(EXE, os.path.join(ROOT, "release_parts"))
        print("已切成 %d 个分卷" % len(parts))
        ok = publish_gitee(tok["GITEE_TOKEN"], tag, tag, gitee_note, parts) and ok

    print("")
    print("=" * 62)
    print("  发布%s" % ("成功" if ok else "部分失败"))
    print("=" * 62)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
