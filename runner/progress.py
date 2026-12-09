"""把原脚本的迭代进度汇总为主日志中的剩余时长。"""

import time


REPORT = None


class ProgressBar:
    """保留原脚本的遍历顺序，只将进度发送给主进程。"""

    def __init__(self, iterable, total=None, desc="", **kwargs):
        self.iterable = iterable
        self.total = total if total is not None else len(iterable)
        self.desc = desc

    def __iter__(self):
        for count, item in enumerate(self.iterable, 1):
            yield item
            REPORT(count, self.total, self.desc)


def duration(seconds):
    """将秒数写成适合长任务的小时、分钟、秒。"""
    if seconds is None:
        return "待采样"
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def log_progress(logger, split, stage, fractions, weights, started):
    """按各序列帧数加权，估计整个当前阶段的剩余时间。"""
    total = sum(weights.values())
    done = sum(weights[name] * fraction for name, fraction in fractions.items())
    elapsed = time.monotonic() - started
    eta = elapsed * (total - done) / done if done else None
    completed = sum(value == 1 for value in fractions.values())
    logger.info(
        "%s | %s | %.1f%% | 序列 %s/%s | 已用 %s | 预计剩余 %s",
        split, stage, 100 * done / total, completed, len(weights),
        duration(elapsed), duration(eta),
    )
