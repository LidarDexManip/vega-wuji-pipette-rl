"""Real-robot runtime (layer: WIRE FORMAT). Fixed-size UDP datagrams on localhost between the policy runner (.venv-rl-head) and the robot
bridge (the Dexmate venv: dexcontrol / dexcomm / wuji_sdk). numpy + stdlib only, imported by both.

Joint order everywhere = the policy's actuator order with the hands split out:
  arm (14)  : L_arm_j1..j7, R_arm_j1..j7                   (dexcontrol left_arm / right_arm)
  hand (40) : left hand 20, right hand 20, each finger-major: thumb cmc_flex cmc_abd mcp ip, index / middle / ring / pinky mcp_flex
              mcp_abd pip dip                               (= the Wuji hand2 joint index order)
"""
import socket

import numpy as np

STATE_PORT, CMD_PORT = 47611, 47612          # bridge -> runner, runner -> bridge (127.0.0.1)
MAGIC_STATE, MAGIC_CMD = 0x56575354, 0x5657434D

# bridge modes
INIT, HOLD, GOTO, RUN, FAULT, ESTOP = range(6)
MODE_NAMES = ('init', 'hold', 'goto', 'run', 'fault', 'estop')
# command kinds
CMD_HOLD, CMD_GOTO, CMD_TICKS, CMD_CLEAR, CMD_RUN = range(5)

STATE = np.dtype([('magic', '<u4'), ('seq', '<u4'), ('t', '<f8'), ('mode', 'u1'), ('execute', 'u1'), ('arms_on', 'u1'), ('hands_on', 'u1'),
                  ('estop_button', 'u1'), ('estop_soft', 'u1'), ('goto_done', 'u1'), ('pad', 'u1'), ('cmd_seq', '<u4'), ('fault', 'S96'),
                  ('arm_q', '<f8', 14), ('arm_qd', '<f8', 14), ('hand_q', '<f8', 40), ('arm_cmd', '<f8', 14), ('hand_cmd', '<f8', 40),
                  ('arm_age', '<f4'), ('hand_age', '<f4', 2), ('stale_ticks', '<u4'), ('ticks', '<u4')])
CMD = np.dtype([('magic', '<u4'), ('seq', '<u4'), ('t', '<f8'), ('kind', 'u1'), ('n', 'u1'), ('pad', 'u2'),
                ('arm_q', '<f8', (2, 14)), ('arm_qd', '<f8', (2, 14)), ('hand_q', '<f8', (2, 40)),
                ('arm_speed', '<f8'), ('hand_speed', '<f8')])


def new_state():
    s = np.zeros((), STATE); s['magic'] = MAGIC_STATE; return s


def new_cmd(kind, seq):
    c = np.zeros((), CMD); c['magic'] = MAGIC_CMD; c['kind'] = kind; c['seq'] = seq; return c


def decode(buf, dtype, magic):
    if len(buf) != dtype.itemsize: return None
    x = np.frombuffer(buf, dtype)[0]
    return x if int(x['magic']) == magic else None


class Endpoint:
    """Non-blocking UDP endpoint bound to 127.0.0.1:listen, sending to 127.0.0.1:send."""
    def __init__(self, listen, send):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(('127.0.0.1', listen)); self.sock.setblocking(False); self.dst = ('127.0.0.1', send)

    def send(self, rec):
        try: self.sock.sendto(rec.tobytes(), self.dst)
        except OSError: pass                  # nobody listening yet

    def drain(self, dtype, magic):
        """all pending datagrams, decoded, oldest first"""
        out = []
        while True:
            try: buf = self.sock.recv(65536)
            except (BlockingIOError, InterruptedError): return out
            x = decode(buf, dtype, magic)
            if x is not None: out.append(x.copy())

    def close(self): self.sock.close()
