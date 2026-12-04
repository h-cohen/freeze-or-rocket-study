#!/usr/bin/env bash
# Build Times/Helvetica/Courier TeX metrics from the system URW (gsfonts) Type 1 fonts,
# for machines whose TeX tree lacks the psnfss font metrics (texlive-fonts-recommended).
# Output goes to paper/.fonts; the Makefile points TFMFONTS/VFFONTS there and loads .fonts/local.map.
# Not needed on a full TeX Live installation.
set -euo pipefail
GS=/usr/share/fonts/type1/gsfonts
OUT="$(cd "$(dirname "$0")" && pwd)/.fonts"
mkdir -p "$OUT" && cd "$OUT"
EC=$(kpsewhich ec.enc); R8=$(kpsewhich 8r.enc)
cp "$R8" . ; : > local.map
# name  afm-file  PostScript-name
while read -r name afm ps; do
  afm2tfm "$GS/$afm.afm" -T "$R8" "${name}8r.tfm" >/dev/null
  afm2tfm "$GS/$afm.afm" -T "$R8" -t "$EC" -v "${name}8t.vpl" "${name}8r.tfm" >/dev/null
  vptovf "${name}8t.vpl" "${name}8t.vf" "${name}8t.tfm" >/dev/null
  echo "${name}8r $ps \" TeXBase1Encoding ReEncodeFont \" <8r.enc <$GS/$afm.pfb" >> local.map
done <<'EOF'
ptmr  n021003l NimbusRomNo9L-Regu
ptmb  n021004l NimbusRomNo9L-Medi
ptmri n021023l NimbusRomNo9L-ReguItal
ptmbi n021024l NimbusRomNo9L-MediItal
phvr  n019003l NimbusSanL-Regu
phvb  n019004l NimbusSanL-Bold
pcrr  n022003l NimbusMonL-Regu
pcrb  n022004l NimbusMonL-Bold
EOF
# Small caps (Times regular and bold): reuse the raw 8r metrics.
for s in r b; do
  afm=$([ $s = r ] && echo n021003l || echo n021004l)
  afm2tfm "$GS/$afm.afm" -T "$R8" -t "$EC" -V "ptm${s}c8t.vpl" "ptm${s}8r.tfm" >/dev/null
  vptovf "ptm${s}c8t.vpl" "ptm${s}c8t.vf" "ptm${s}c8t.tfm" >/dev/null
done
# iclr2026_conference.sty loads the raw font name `phvb'.
cp phvb8r.tfm phvb.tfm
echo "phvb NimbusSanL-Bold \" TeXBase1Encoding ReEncodeFont \" <8r.enc <$GS/n019004l.pfb" >> local.map
echo "fonts written to $OUT"
