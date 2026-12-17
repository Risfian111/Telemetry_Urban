"""Uji perilaku indikator strategi Mobile.html di Chrome/Edge headless (tanpa broker: mqtt di-stub).

    python integration/check_mobile_strategy.py "C:/.../Telemetry Electric/Mobile.html" [--screenshot out.png]

Halaman disalin ke folder sementara; Mobile.html asli tidak diubah. Leaflet tetap dimuat dari CDN.
Keluar dengan kode 1 bila ada skenario gagal.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BROWSERS = [r"C:/Program Files/Google/Chrome/Application/chrome.exe",
            r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "google-chrome", "chromium", "chromium-browser"]
MQTT_CDN = '<script src="https://unpkg.com/mqtt@5.0.5/dist/mqtt.min.js"></script>'
STUB = '<script>\nwindow.__h={};\nwindow.mqtt={connect(){const c={options:{reconnectPeriod:1000},on(e,f){window.__h[e]=f;return c;},subscribe(t,o,cb){cb&&cb(null);},end(){}};return c;}};\n</script>'
TEST = "<script>\n(async function(){\n  const out=[]; let fail=0;\n  const sleep=ms=>new Promise(r=>setTimeout(r,ms));\n  const act=()=>document.getElementById('stratAction').textContent;\n  const hint=()=>document.getElementById('stratHint').textContent;\n  const kn=k=>k/1.852;\n  const msg=(o)=>window.__h.message('vesc/data', new TextEncoder().encode(JSON.stringify(Object.assign({erpm:0,voltIn:58,current:0,currIn:0,wattHours:0,satellites:8,gpsValid:true},o))));\n  const chk=(name,exp)=>{const a=act(); const ok=a===exp; if(!ok)fail++; out.push((ok?'PASS ':'FAIL ')+name+': '+a+' | '+hint());};\n  localStorage.clear(); document.getElementById('stratLow').value='19.8'; document.getElementById('stratHigh').value='27.4';\n  connectMqtt(); window.__h.connect(); chk('connect',''+'—');\n  msg({speed:kn(23)}); chk('dalam pita tanpa state','—');\n  msg({speed:kn(19)}); chk('<= GAS','GAS');\n  msg({speed:kn(23)}); chk('hold GAS','GAS');\n  msg({speed:kn(28)}); chk('>= LEPAS','LEPAS');\n  msg({speed:kn(23)}); chk('hold LEPAS','LEPAS');\n  msg({speed:kn(23),gpsValid:false}); chk('gpsValid false','—');\n  msg({speed:kn(23)}); chk('state hilang setelah invalid','—');\n  msg({speed:kn(19),satellites:3}); chk('satelit 3','—');\n  msg({speed:kn(19),gpsValid:false,ekfValid:true,ekfSpeed:5}); chk('tanpa fallback EKF','—');\n  msg({speed:kn(19)}); chk('GAS lagi','GAS');\n  await sleep(2700); chk('watchdog kedaluwarsa','—');\n  msg({speed:kn(19)}); chk('GAS setelah data baru','GAS');\n  window.__h.reconnect(); chk('reconnect','—');\n  msg({speed:kn(23)}); chk('pita setelah reconnect','—');\n  msg({speed:kn(19)}); chk('GAS','GAS');\n  msg({speed:kn(23)}); chk('hold GAS sebelum ganti ambang','GAS');\n  document.getElementById('stratHigh').value='30'; document.getElementById('stratHigh').dispatchEvent(new Event('change'));\n  chk('ganti ambang reset','—'); msg({speed:kn(23)}); chk('pita setelah ganti ambang','—');\n  document.getElementById('stratLow').value='31'; document.getElementById('stratLow').dispatchEvent(new Event('change'));\n  msg({speed:kn(10)}); chk('ambang terbalik','—');\n  document.getElementById('stratLow').value='19.8'; document.getElementById('stratHigh').value='27.4';\n  document.getElementById('stratLow').dispatchEvent(new Event('change'));\n  const shot=location.hash.slice(1);\n  if(shot==='gas'){ msg({speed:kn(19)}); setInterval(()=>msg({speed:kn(19)}),300); }\n  if(shot==='stale'){ msg({speed:kn(19)}); await sleep(2700); }\n  const pre=document.createElement('pre'); pre.id='testOut'; pre.textContent='RESULT fail='+fail+'\\n'+out.join('\\n'); pre.style.display='none';\n  document.body.appendChild(pre); document.title='DONE fail='+fail;\n})();\n</script>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mobile_html")
    ap.add_argument("--screenshot", help="PNG ukuran ponsel 390x844 saat indikator GAS")
    a = ap.parse_args()
    exe = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if exe is None:
        print("Chrome/Edge tidak ditemukan — uji layar TIDAK dijalankan")
        return 2
    src = Path(a.mobile_html).read_text(encoding="utf-8")
    if MQTT_CDN not in src:
        print("tag mqtt CDN tidak ditemukan — sesuaikan MQTT_CDN")
        return 2
    src = src.replace(MQTT_CDN, STUB)
    i = src.rindex("</body>")
    src = src[:i] + TEST + src[i:]
    with tempfile.TemporaryDirectory() as td:
        page = Path(td) / "mobile_test.html"
        page.write_text(src, encoding="utf-8")
        common = [exe, "--headless=new", "--disable-gpu", f"--user-data-dir={Path(td) / 'prof'}"]
        dom = subprocess.run(common + ["--virtual-time-budget=15000", "--dump-dom", page.as_uri()],
                             capture_output=True, text=True, encoding="utf-8", timeout=120).stdout
        m = re.search(r'<pre id="testOut"[^>]*>(.*?)</pre>', dom, re.S)
        if not m:
            print("hasil uji tidak ditemukan (script halaman error?)")
            return 1
        text = html.unescape(m.group(1))
        print(text)
        if a.screenshot:
            subprocess.run(common + ["--hide-scrollbars", "--window-size=390,844", "--virtual-time-budget=6000",
                                     f"--screenshot={Path(a.screenshot).resolve()}", page.as_uri() + "#gas"],
                           capture_output=True, timeout=120)
        return 0 if text.startswith("RESULT fail=0") else 1


if __name__ == "__main__":
    sys.exit(main())
