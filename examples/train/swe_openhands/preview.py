"""Preview the first epoch with SkyRL's multi-worker sampler and a private RNG."""
import os
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torchdata.stateful_dataloader import StatefulDataLoader


if __name__ == "__main__":
    ids = [r["instance"]["instance_id"] for r in pq.read_table(".swe/data/train.parquet").to_pylist()]
    loader = StatefulDataLoader(ids, batch_size=1, shuffle=True, num_workers=2, drop_last=True,
                                generator=torch.Generator().manual_seed(42))
    (Path(os.environ["SWE_IMAGES"]) / "order").write_text("".join(uid + "\n" for (uid,) in loader))
