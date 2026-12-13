"""Download real satellite deforestation alerts from the Global Forest Watch
Data API for a study region (run this on your own computer).

Only the Python standard library is used. Your API key is read from the
GFW_API_KEY environment variable (or typed in when asked) and is never
written to disk or to the repository.

Steps
-----
1. Create a free account on https://www.globalforestwatch.org (or with the
   ``signup`` command below; GFW then e-mails you a password).
2. Get an API key (valid one year):
       python scripts/download_gfw.py key
   then set it in your terminal:
       Windows (cmd):   set GFW_API_KEY=your-key
       PowerShell:      $env:GFW_API_KEY="your-key"
       macOS/Linux:     export GFW_API_KEY=your-key
3. Check what fields the dataset offers (optional):
       python scripts/download_gfw.py fields --dataset dist
4. Download:
       python scripts/download_gfw.py download --region hazara --dataset dist --start 2023-01-01 --end 2026-12-01
   This writes data/raw/hazara_dist.csv (aggregated to ~250 m points with a
   pixel count, which keeps the file small).
5. Coverage check (the proposal's first task):
       python scripts/download_gfw.py summary data/raw/hazara_dist.csv

Datasets: ``dist`` = umd_glad_dist_alerts (DIST-ALERT, global, needed for
northern Pakistan); ``integrated`` = gfw_integrated_alerts (GLAD-L, GLAD-S2,
RADD; tropics only).

Licence of the data: Global Forest Watch / WRI, CC BY 4.0.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import io
import http.client
import json
import os
import ssl
import sys
import time
import urllib.parse
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alertgsg.regions import REGIONS, get_region  # noqa: E402

API = "https://data-api.globalforestwatch.org"
DATASETS = {"dist": "umd_glad_dist_alerts", "integrated": "gfw_integrated_alerts"}
AGG_DEG = 0.0025  # ~250 m aggregation of alert pixels
TILE_DEG = 0.5


# --------------------------------------------------------------------------- http
# http.client is used directly (not urllib) so that the request matches the
# documented curl examples exactly: the key header is sent as "x-api-key"
# (urllib would rewrite it to "X-api-key"), and the 307 redirect that
# ".../latest/query" returns (to the newest dataset version) is followed for
# POST requests, which urllib refuses to do.
# Note: in our tests GFW still rejected newly created keys for queries
# ("Request is missing valid API key"); the cause is on the GFW side.
REDIRECTS = (301, 302, 303, 307, 308)


def _connection(host: str, port: int | None, timeout: int) -> http.client.HTTPSConnection:
    ctx = ssl.create_default_context()
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        p = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)
        conn = http.client.HTTPSConnection(p.hostname, p.port or 8080, timeout=timeout, context=ctx)
        conn.set_tunnel(host, port or 443)
        return conn
    return http.client.HTTPSConnection(host, port or 443, timeout=timeout, context=ctx)


def _request(method: str, path: str, *, key: str | None = None, token: str | None = None,
             json_body: dict | None = None, form: dict | None = None, timeout: int = 300, _hops: int = 0) -> bytes:
    url = path if path.startswith("http") else API + path
    parts = urllib.parse.urlsplit(url)
    headers = {"user-agent": "alert-gsg-research-client", "accept": "*/*"}
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode()
        headers["content-type"] = "application/json"
    elif form is not None:
        data = urllib.parse.urlencode(form).encode()
        headers["content-type"] = "application/x-www-form-urlencoded"
    if key:
        headers["x-api-key"] = key  # exact lower-case header name (see note above)
    if token:
        headers["authorization"] = f"Bearer {token}"
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    conn = _connection(parts.hostname, parts.port, timeout)
    try:
        conn.request(method, target, body=data, headers=headers)
        resp = conn.getresponse()
        status, body = resp.status, resp.read()
        location = resp.getheader("Location")
    finally:
        conn.close()
    if status in REDIRECTS and location and _hops < 5:
        new_url = urllib.parse.urljoin(url, location)
        if status == 303 or (status in (301, 302) and method == "POST"):
            method, json_body, form = "GET", None, None
        return _request(method, new_url, key=key, token=token, json_body=json_body, form=form, timeout=timeout, _hops=_hops + 1)
    if status >= 400:
        text = body.decode(errors="replace")[:600]
        if status in (401, 403):
            raise AuthError(f"HTTP {status} from {url}\n{text}")
        raise RuntimeError(f"HTTP {status} from {url}\n{text}")
    return body


class AuthError(RuntimeError):
    """The API rejected the key (HTTP 401/403): retrying or splitting will not help."""


def _clean_key(raw: str | None) -> str:
    # Windows `set GFW_API_KEY="abc"` keeps the quotes; copy-paste often adds spaces.
    return (raw or "").strip().strip('"').strip("'").strip()


def _api_key(args) -> str:
    key = _clean_key(os.environ.get("GFW_API_KEY") or getattr(args, "api_key", None))
    if not key:
        print("GFW_API_KEY is not set in this terminal window.")
        key = _clean_key(getpass.getpass("Paste your GFW API key (input hidden): "))
    if not key:
        sys.exit("No API key. Run:  python scripts/download_gfw.py key")
    return key


# --------------------------------------------------------------------------- commands
def cmd_signup(args) -> None:
    name = input("Your name: ").strip()
    email = input("E-mail: ").strip()
    out = _request("POST", "/auth/sign-up", json_body={"name": name, "email": email})
    print(out.decode())
    print("\nCheck your e-mail for the password, then run:  python scripts/download_gfw.py key")


def cmd_key(args) -> None:
    email = input("GFW account e-mail: ").strip()
    password = getpass.getpass("GFW password (input hidden): ")
    tok = json.loads(_request("POST", "/auth/token", form={"username": email, "password": password}))
    token = tok.get("data", tok).get("access_token")
    if not token:
        sys.exit(f"Could not get an access token: {tok}")
    org = input("Organisation (e.g. your university): ").strip() or "University"
    body = {"alias": f"alert-gsg-{int(time.time())}", "email": email, "organization": org, "domains": []}
    res = json.loads(_request("POST", "/auth/apikey", token=token, json_body=body))
    key = res.get("data", res).get("api_key")
    print("\nYour API key (keep it private, do NOT commit it):\n")
    print(f"  {key}\n")
    print("Set it for this terminal, e.g. on Windows cmd:  set GFW_API_KEY=" + str(key))


def _fields(dataset: str, key: str) -> list[str]:
    raw = json.loads(_request("GET", f"/dataset/{dataset}/latest/fields", key=key))
    items = raw.get("data", raw)
    names = []
    for it in items:
        if isinstance(it, dict):
            names.append(it.get("pixel_meaning") or it.get("name") or it.get("field_name") or "")
        else:
            names.append(str(it))
    return [n for n in names if n]


def _pick(fields: list[str], dataset: str, suffix: str) -> str | None:
    own = [f for f in fields if f.startswith(dataset) and f.endswith(suffix)]
    anyf = [f for f in fields if f.endswith(suffix)]
    return (own or anyf or [None])[0]


def _probe(key: str, dataset: str = DATASETS["dist"], date_f: str | None = None) -> tuple[bool, str]:
    """Check the key with a tiny real query (one week, ~1 km box in Galiyat).

    The /auth/apikey/{key}/validate endpoint needs an admin login, so a real
    query is the only reliable test for a normal user.
    """
    if date_f is None:
        try:
            date_f = _pick(_fields(dataset, key), dataset, "__date") or f"{dataset}__date"
        except (AuthError, RuntimeError) as exc:
            return False, str(exc).splitlines()[-1][:300]
    d1 = date.today()
    d0 = date.fromordinal(d1.toordinal() - 7)
    sql = f"SELECT latitude, longitude, {date_f} FROM results WHERE {date_f} >= '{d0}' AND {date_f} < '{d1}'"
    try:
        _query(dataset, sql, _poly(34.05, 73.39, 34.06, 73.40), key)
        return True, "a test query to the DIST-ALERT dataset succeeded"
    except AuthError as exc:
        return False, str(exc).splitlines()[-1][:300]
    except (RuntimeError, OSError, http.client.HTTPException) as exc:
        return True, f"key accepted, but the test query had another problem: {str(exc).splitlines()[0][:200]}"


def cmd_checkkey(args) -> None:
    key = _api_key(args)
    print(f"Key in use: {len(key)} characters, starts with '{key[:4]}...' (never share the full key)")
    ok, detail = _probe(key)
    print(("VALID: " if ok else "NOT VALID: ") + detail)
    if not ok:
        print("Create a new key with:  python scripts/download_gfw.py key")


def cmd_fields(args) -> None:
    ds = DATASETS[args.dataset]
    for f in _fields(ds, _api_key(args)):
        print(f)


def _chunks(start: date, end: date, months: int):
    cur = start
    while cur < end:
        m = cur.month - 1 + months
        nxt = date(cur.year + m // 12, m % 12 + 1, 1)
        yield cur, min(nxt, end)
        cur = nxt


def _tiles(region):
    s, w, n, e = region.bbox
    lat = s
    while lat < n - 1e-9:
        lon = w
        while lon < e - 1e-9:
            yield (lat, lon, min(lat + TILE_DEG, n), min(lon + TILE_DEG, e))
            lon += TILE_DEG
        lat += TILE_DEG


def _poly(s, w, n, e) -> dict:
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def _query(ds, sql, geom, key):
    return _request("POST", f"/dataset/{ds}/latest/query/csv", key=key, json_body={"sql": sql, "geometry": geom})


def _fetch_window(ds, cols, tile, d0, d1, key, agg, depth=0):
    date_f, conf_f, tcd_f = cols
    sel = ["latitude", "longitude", date_f] + ([conf_f] if conf_f else []) + ([tcd_f] if tcd_f else [])
    sql = f"SELECT {', '.join(sel)} FROM results WHERE {date_f} >= '{d0.isoformat()}' AND {date_f} < '{d1.isoformat()}'"
    try:
        raw = _query(ds, sql, _poly(*tile), key)
    except AuthError:
        raise
    except (RuntimeError, OSError, http.client.HTTPException) as exc:
        if depth < 4 and (d1 - d0).days > 7:
            mid = d0 + (d1 - d0) / 2
            print(f"    request failed ({str(exc).splitlines()[0]}); splitting {d0}..{d1}")
            return _fetch_window(ds, cols, tile, d0, mid, key, agg, depth + 1) + _fetch_window(ds, cols, tile, mid, d1, key, agg, depth + 1)
        raise
    n = 0
    for row in csv.DictReader(io.StringIO(raw.decode())):
        try:
            lat = float(row["latitude"])
            lon = float(row["longitude"])
        except (KeyError, ValueError):
            continue
        la = (lat // AGG_DEG) * AGG_DEG + AGG_DEG / 2
        lo = (lon // AGG_DEG) * AGG_DEG + AGG_DEG / 2
        conf = row.get(conf_f, "") if conf_f else "high"
        tcd = row.get(tcd_f, "") if tcd_f else ""
        tcd_bin = "" if tcd in ("", None) else str(int(float(tcd) // 10 * 10 + 5))
        agg[(round(la, 5), round(lo, 5), row[date_f][:10], conf, tcd_bin)] += 1
        n += 1
    return n


def cmd_download(args) -> None:
    key = _api_key(args)
    region = get_region(args.region)
    ds = DATASETS[args.dataset]
    fields = _fields(ds, key)
    date_f = _pick(fields, ds, "__date")
    conf_f = _pick(fields, ds, "__confidence")
    tcd_f = next((f for f in fields if "tree_cover_density" in f and "percent" in f), None) if args.tree_cover else None
    if not date_f:
        sys.exit(f"No *__date field found for {ds}. Fields: {fields}")
    ok, detail = _probe(key, ds, date_f)
    if not ok:
        sys.exit(
            f"Your API key was rejected by GFW ({detail}).\n"
            "Check it with:  python scripts/download_gfw.py checkkey\n"
            "Or make a new one with:  python scripts/download_gfw.py key"
        )
    print(f"Dataset {ds}: date={date_f}, confidence={conf_f}, tree cover={tcd_f}")

    out = Path(args.out or ROOT / "data" / "raw" / f"{region.key}_{args.dataset}.csv")
    part_dir = out.parent / f".{out.stem}_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    tiles = list(_tiles(region))
    windows = list(_chunks(start, end, args.months))
    total = len(tiles) * len(windows)
    done = 0
    for ti, tile in enumerate(tiles):
        for d0, d1 in windows:
            done += 1
            part = part_dir / f"t{ti}_{d0}_{d1}.csv"
            if part.exists():
                continue  # resume support
            agg: dict = defaultdict(int)
            try:
                n = _fetch_window(ds, (date_f, conf_f, tcd_f), tile, d0, d1, key, agg)
            except AuthError as exc:
                sys.exit(f"GFW rejected the API key:\n{exc}\nRun:  python scripts/download_gfw.py checkkey")
            with part.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["latitude", "longitude", "alert_date", "confidence", "tree_cover", "count"])
                for (la, lo, d, c, t), cnt in agg.items():
                    w.writerow([la, lo, d, c, t, cnt])
            print(f"  [{done}/{total}] tile {ti} {d0}..{d1}: {n} pixels")
            time.sleep(args.pause)

    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["latitude", "longitude", "alert_date", "confidence", "tree_cover", "count"])
        for part in sorted(part_dir.glob("*.csv")):
            with part.open() as ph:
                r = csv.reader(ph)
                next(r, None)
                for row in r:
                    w.writerow(row)
    print(f"\nSaved {out}")
    cmd_summary(argparse.Namespace(csv=str(out)))


def cmd_summary(args) -> None:
    from alertgsg.gfw_loader import load_gfw_csv, summarise

    df = load_gfw_csv(args.csv)
    print(json.dumps(summarise(df), indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("signup", help="create a GFW Data API account").set_defaults(fn=cmd_signup)
    sub.add_parser("key", help="create an API key").set_defaults(fn=cmd_key)
    sub.add_parser("checkkey", help="check that GFW accepts your API key").set_defaults(fn=cmd_checkkey)
    f = sub.add_parser("fields", help="list dataset fields")
    f.add_argument("--dataset", choices=DATASETS, default="dist")
    f.set_defaults(fn=cmd_fields)
    d = sub.add_parser("download", help="download alerts for a region")
    d.add_argument("--region", choices=REGIONS, default="hazara")
    d.add_argument("--dataset", choices=DATASETS, default="dist")
    d.add_argument("--start", default="2023-01-01")
    d.add_argument("--end", default=date.today().isoformat())
    d.add_argument("--months", type=int, default=3, help="months per request")
    d.add_argument("--no-tree-cover", dest="tree_cover", action="store_false")
    d.add_argument("--pause", type=float, default=0.5)
    d.add_argument("--out")
    d.set_defaults(fn=cmd_download)
    s = sub.add_parser("summary", help="coverage summary of a downloaded CSV")
    s.add_argument("csv")
    s.set_defaults(fn=cmd_summary)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
