"""그래프 출력 공통 함수."""

from pathlib import Path

import matplotlib.pyplot as plt


def finish(fig, save_path=None, dpi=150):
    """save_path가 있으면 저장하고, 노트북에서는 화면에도 출력한다."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi)
        print("Saved:", save_path)
    plt.show()
    plt.close(fig)
