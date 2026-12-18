#!/usr/bin/env python3
"""Count draft characters and flag style patterns for manual review."""
import argparse
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('draft', type=Path, help='UTF-8 plain-text draft, including headings')
p.add_argument('--limit', type=int, default=2500)
a = p.parse_args()
s = a.draft.read_text(encoding='utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')
# Keep all content, including any terminal newline. Save exactly what is submitted.
counts = {'LF 포함': len(s), 'CRLF 포함': len(s.replace('\n', '\r\n')), '모든 공백 제외': sum(not c.isspace() for c in s)}
for k, v in counts.items():
    print(f'{k}: {v:,}자 / {a.limit:,}자 (잔여 {a.limit-v:,})')
patterns = {
    '가운뎃점': r'[\u00b7\u318d\u2027\u30fb\u0387\u2219]',
    '자기방어 후보(문맥 확인)': r'아닙니다|불과합니다|부족하지만|비록|못했지만|경험이 부족',
    '상투어 후보(문맥 확인)': r'첫째|둘째|셋째|극대화|견인|혁신적인|도모하|끊임없이 성장|체득했|역량을 접목',
}
for name, pat in patterns.items():
    matches = [(i + 1, m.group()) for i, line in enumerate(s.splitlines()) for m in re.finditer(pat, line)]
    print(f'{name}: {len(matches)}건' + (f' {matches}' if matches else ''))
print('판정:', '제한 이내(LF 및 CRLF)' if counts['CRLF 포함'] <= a.limit else '분량 조정 필요(CRLF 기준)')
