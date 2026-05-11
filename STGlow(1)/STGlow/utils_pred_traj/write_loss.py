import csv
import os

def log_loss_to_csv(epoch, loss_dict, loss=False, ADE=False):
    # 如果文件不存在，写入 header
    if loss:
        log_file = r'/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/result/loss/loss_log.csv'
    if ADE:
        log_file = r'/home/pc/code/STGlow-UAV/STGlow(1)/STGlow/result/loss/ADE_log.csv'
    write_header = not os.path.exists(log_file)

    with open(log_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch'] + list(loss_dict.keys()))
        if write_header:
            writer.writeheader()
        row = {'epoch': epoch}
        row.update(loss_dict)
        writer.writerow(row)
