import pandas as pd
import matplotlib.pyplot as plt


def plot_vehicle_statistics(csv_path, output_path):
    """
    读取越线事件 CSV，生成按车型和方向统计的柱状图。
    """
    df = pd.read_csv(csv_path)

    if df.empty:
        print("CSV 中没有统计记录，暂不生成图表。")
        return

    summary = df.groupby(
        ["vehicle_type", "direction"]
    ).size().unstack(fill_value=0)

    summary.plot(kind="bar", figsize=(8, 5))
    plt.title("Vehicle Count by Type and Direction")
    plt.xlabel("Vehicle Type")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
