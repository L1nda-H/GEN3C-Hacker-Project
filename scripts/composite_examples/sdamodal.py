"""SDAmodal arguments shared by the composite demo runners."""

import os
from pathlib import Path


def sdamodal_arguments():
    checkpoint = Path(os.environ.get('SDAMODAL_CHECKPOINT', 'checkpoints/ckpt_SDAmodal.tar')).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing {checkpoint}; see docs/SDAMODAL_INTEGRATION.md')
    return [
        '--sdamodal_checkpoint', str(checkpoint),
        '--sdamodal_dift_model', os.environ.get('SDAMODAL_DIFT_MODEL', 'sd2-community/stable-diffusion-2-1'),
    ]
