import re
import csv
from pathlib import Path

log_path = Path('training_progress_improved.log')
out_csv = Path('model/epochs_metrics.csv')
out_csv.parent.mkdir(parents=True, exist_ok=True)

pattern_epoch = re.compile(r'EPOCH\s+(\d+)/50\s+COMPLETE')
pattern_duration = re.compile(r'Duration:\s*([0-9\.]+)\s*seconds')
pattern_acc = re.compile(r'Train Accuracy:\s*([0-9\.]+)\s*\|\s*Val Accuracy:\s*([0-9\.]+)')
pattern_loss = re.compile(r'Train Loss:\s*([0-9\.]+)\s*\|\s*Val Loss:\s*([0-9\.]+)')

rows = []
with log_path.open('r', encoding='utf-8', errors='ignore') as f:
    lines = f.readlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = pattern_epoch.search(line)
        if m:
            epoch = int(m.group(1))
            # Assume next lines follow known order
            dur = acc_tr = acc_val = loss_tr = loss_val = ''
            if i+1 < len(lines):
                md = pattern_duration.search(lines[i+1])
                if md:
                    dur = md.group(1)
            if i+2 < len(lines):
                ma = pattern_acc.search(lines[i+2])
                if ma:
                    acc_tr = ma.group(1)
                    acc_val = ma.group(2)
            if i+3 < len(lines):
                ml = pattern_loss.search(lines[i+3])
                if ml:
                    loss_tr = ml.group(1)
                    loss_val = ml.group(2)
            rows.append({
                'epoch': epoch,
                'duration_sec': dur,
                'train_accuracy': acc_tr,
                'val_accuracy': acc_val,
                'train_loss': loss_tr,
                'val_loss': loss_val,
            })
            i += 4
        else:
            i += 1

rows.sort(key=lambda r: r['epoch'])

with out_csv.open('w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['epoch','duration_sec','train_accuracy','val_accuracy','train_loss','val_loss'])
    w.writeheader()
    w.writerows(rows)

print(f'Wrote {len(rows)} epochs to {out_csv}')
