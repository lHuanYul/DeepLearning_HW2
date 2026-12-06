"""在背景執行子程序並逐行回傳輸出，供 GUI 以 after() 輪詢顯示，避免畫面卡住。"""
import os
import queue
import subprocess
import threading


class ProcessRunner:
    def __init__(self):
        self.proc = None
        # ("line", str) 或 ("done", returncode)
        self.queue = queue.Queue()

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd, cwd=None, env=None):
        if self.running:
            raise RuntimeError("已有程序在執行中")
        full_env = os.environ.copy()
        full_env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
        if env:
            full_env.update(env)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            cmd, cwd=cwd, env=full_env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", bufsize=1,
            creationflags=flags,
        )
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        for line in proc.stdout:
            self.queue.put(("line", line))
        proc.stdout.close()
        self.queue.put(("done", proc.wait()))

    def stop(self):
        if self.running:
            self.proc.terminate()

    def drain(self):
        """取出目前所有待處理訊息。"""
        items = []
        while True:
            try:
                items.append(self.queue.get_nowait())
            except queue.Empty:
                return items
