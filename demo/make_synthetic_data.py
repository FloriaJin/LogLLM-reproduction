"""Generate a tiny synthetic log dataset so the demo runs with no downloads.

The format matches what CustomDataset expects: a CSV with columns
``Content`` (log messages in a sequence joined by ' ;-; ') and ``Label``
(0 = normal, 1 = anomalous). Deliberately imbalanced so BalancedSampler has
something to do.
"""
import argparse
import os
import random

NORMAL_MSGS = [
    "Received block blk_-1608999687919862906 of size 91178 from 10.250.19.102",
    "PacketResponder 1 for block blk_38865049064139660 terminating",
    "Receiving block blk_-1608999687919862906 src: /10.250.19.102 dest: /10.250.19.102",
    "BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.19.102 is added",
    "Verification succeeded for blk_-1608999687919862906",
]
ANOMALOUS_MSGS = [
    "Exception in receiveBlock for block blk_-9073992586687739 java.io.IOException",
    "writeBlock blk_572492839287398 received exception java.net.SocketTimeoutException",
    "PendingReplicationMonitor timed out block blk_-90739925866 abnormal state",
    "DataNode failed to read from 10.251.31.5:50010 connection reset",
    "Got error for OP_READ_BLOCK blk_-572492839 at unexpected offset",
]


def make_sequence(pool, k):
    return " ;-; ".join(random.choice(pool) for _ in range(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'synthetic.csv'))
    ap.add_argument('--n_normal', type=int, default=180)
    ap.add_argument('--n_anomalous', type=int, default=20)
    ap.add_argument('--seq_len', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    rows = []
    for _ in range(args.n_normal):
        rows.append((make_sequence(NORMAL_MSGS, args.seq_len), 0))
    for _ in range(args.n_anomalous):
        # anomalous sequences mix in a couple of anomalous lines
        msgs = [random.choice(NORMAL_MSGS) for _ in range(args.seq_len - 2)]
        msgs += [random.choice(ANOMALOUS_MSGS) for _ in range(2)]
        random.shuffle(msgs)
        rows.append((" ;-; ".join(msgs), 1))
    random.shuffle(rows)

    import csv
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Content', 'Label'])
        w.writerows(rows)
    print(f"Wrote {len(rows)} sequences to {args.out} "
          f"({args.n_normal} normal / {args.n_anomalous} anomalous)")


if __name__ == '__main__':
    main()
