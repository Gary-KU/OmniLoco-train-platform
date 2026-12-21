"""Keyboard event filtering and non-extrapolating pose playback."""
from collections import deque
import math


def reached_tilt(pitch, roll, pitch_limit, roll_limit):
    # ZYX pitch folds back after 90 degrees. The roll branch then flips.
    return abs(pitch) >= pitch_limit or abs(roll) >= roll_limit


def passive_angles(matrix):
    """MuJoCo body rotation, same ZYX convention as pitch_roll_wxyz."""
    return (math.atan2(-matrix[6], math.hypot(matrix[0], matrix[3])),
            math.atan2(matrix[7], matrix[8]))


class HeldKeys:
    def __init__(self, debounce=.08):
        self.down = set()
        self.until = {}
        self.debounce = debounce

    def clear(self):
        self.down.clear()
        self.until.clear()

    def event(self, key, pressed, now):
        if pressed:
            if key in ('SPACE', 'R'):
                self.clear()
            self.down.add(key)
            self.until.pop(key, None)
            if key in ('UP','DOWN','W','S'):
                self.until.clear()
        elif key in self.down:
            self.down.remove(key)
            if key in ('UP','DOWN','W','S') and not self.down.intersection({'UP','DOWN','W','S'}):
                self.until[key] = now + self.debounce

    def read(self, now, focused):
        if not focused:
            self.clear()
        self.until = {k:t for k,t in self.until.items() if t>now}
        return self.down.union(self.until)


class Playback:
    """Consume all worker poses on a delayed timeline, even between slow draws."""
    def __init__(self):
        self.frames = deque(maxlen=32)
        self.playhead = None
        self.clock = None
        self.period = .01

    def add(self, stamp, pose, reset=False):
        if reset or pose is None:
            self.frames.clear()
            self.playhead = self.clock = None
        if pose is not None:
            if self.frames:
                gap = stamp-self.frames[-1][0]
                self.period += .08*(min(.1,max(.005,gap))-self.period)
            self.frames.append((stamp,pose))

    def sample(self, now):
        if not self.frames:
            return None
        end = self.frames[-1][0]
        if self.clock is None:
            self.playhead = self.frames[0][0]-2*self.period
        else:
            # Gently correct buffer depth without rewinding at the next tick.
            error = end-self.playhead-2*self.period
            rate = max(.90,min(1.10,1+error*3))
            self.playhead = min(end,self.playhead+(now-self.clock)*rate)
        self.clock = now
        while len(self.frames)>1 and self.frames[1][0]<=self.playhead:
            self.frames.popleft()
        t,a = self.frames[0]
        if len(self.frames)==1 or self.playhead<=t:
            return a,a,0.
        u,b = self.frames[1]
        return a,b,(self.playhead-t)/(u-t)
