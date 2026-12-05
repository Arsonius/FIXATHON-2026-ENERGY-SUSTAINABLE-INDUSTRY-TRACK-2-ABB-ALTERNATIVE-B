#!/bin/sh
# Copy the dashboard into publish/ for the web version.
# The host serves index.html as the entry page, so the full report becomes index.html
# and links to full-report.html point there.
set -e
cd "$(dirname "$0")/.."
rm -rf publish && mkdir publish
cp dashboard/full-report.html publish/index.html
for f in results-at-a-glance.html operator-analyst-view.html; do
  sed -e 's#href="full-report\.html\([#"]\)#href="index.html\1#g' \
      -e 's#<script src="chart\.umd\.min\.js">#<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js">#' \
      "dashboard/$f" > "publish/$f"
done
cp dashboard/data.js publish/data.js
# The local pages load Chart.js from dashboard/chart.umd.min.js so they work offline.
# The web copy needs internet anyway, so it loads the same Chart.js 4.4.1 from the CDN.
echo "Built publish/: $(ls publish | tr '\n' ' ')"
