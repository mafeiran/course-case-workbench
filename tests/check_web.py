import base64
import io
import json
import re
import sys
from urllib.request import Request, urlopen

import openpyxl


origin = sys.argv[1]
with urlopen(origin) as browser:
    page = browser.read().decode()
token = re.search(r'const token = "([^"]+)"', page).group(1)


def call(endpoint, value):
    request = Request(origin + endpoint, headers={"Content-Type":"application/json", "Origin": origin,
                      "X-Local-Token":token}, data=json.dumps(value).encode())
    with urlopen(request) as browser:
        return json.load(browser)


assert len(call("/describe", {})) >= 20
excel = openpyxl.Workbook()
sheet = excel.active
sheet.title = "考试题"
sheet.append(["面积", "房租"])
for x, y in [(1,3),(2,5),(3,7),(4,9)]:
    sheet.append([x,y])
raw = io.BytesIO()
excel.save(raw)
result = call("/import", {"name":"test.xlsx","sheet":"考试题","content":base64.b64encode(raw.getvalue()).decode()})
fit = call("/run", {"operation":"ols","arguments":{"table":result,"features":["面积"],"target":"房租"}})
assert abs(fit["coefficients"]["面积"]["estimate"]-2) < 1e-8
print("Web page, Excel import and regression API OK")
