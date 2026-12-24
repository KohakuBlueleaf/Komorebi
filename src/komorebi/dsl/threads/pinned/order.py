"""The steps of every thread in the order each core does them: a value sent is met with
its wait, and no core's list can wait for a later step of another's."""

from collections import defaultdict, deque

from komorebi.dsl.front.names import spelling
from komorebi.errors import ProgramError


def order(owner, threads, ranks):
    """{rank: [(thread, step)]} of `threads` {(method, number): steps}, thread i of a
    method on rank i mod the ranks; each wait's value is the one sent (`same`). A core
    runs its threads in turn, each until it stands at a wait nobody has answered."""
    standing = defaultdict(list)
    for thread in threads:
        standing[thread[1] % ranks].append([thread, 0])
    mail, lists = defaultdict(deque), {rank: [] for rank in standing}
    moved = True
    while moved:
        moved = False
        for rank, here in standing.items():
            for each in here:
                thread, at = each
                steps = threads[thread]
                while at < len(steps) and meets(thread, steps[at], mail, ranks):
                    lists[rank].append((thread, steps[at]))
                    at, moved = at + 1, True
                each[1] = at
    check(owner, threads, standing, mail)
    return lists


def meets(thread, step, mail, ranks):
    """Whether a step can be done now: a wait takes the value sent to it, which goes on
    as it is within a core."""
    if step.kind == "send":
        mail[thread, step.to].append((step, step.takes[0]))
    if step.kind != "wait":
        return True
    sent = mail[step.to, thread]
    if not sent:
        return False
    step.sender, value = sent.popleft()
    step.out.count = value.count
    if thread[1] % ranks == step.to[1] % ranks:
        step.out.same = value
    return True


def check(owner, threads, standing, mail):
    """Refuses threads that would wait for ever, and values nobody waits for."""
    name = owner.cls.__name__
    parked = []
    for here in standing.values():
        for thread, at in here:
            if at < len(threads[thread]):
                step = threads[thread][at]
                parked.append((thread, step))
    if parked:
        said = "; ".join(
            f"thread {number} of {method} stands at line {step.line}, "
            f"km.{spelling('word_wait')}(self.{step.to[0]}[{step.to[1]}])"
            + ("" if step.to in threads else ", a thread that was not started")
            for (method, number), step in parked[:3]
        )
        raise ProgramError(
            f"{name}: {len(parked)} of {len(threads)} threads would wait for a value "
            f"nobody gives: {said}"
        )
    unread = [(pair, sent[0][0]) for pair, sent in mail.items() if sent]
    if unread:
        ((method, number), to), step = unread[0]
        raise ProgramError(
            f"{name}: {len(unread)} value(s) are sent to threads that never wait for "
            f"them: line {step.line}, thread {number} of {method} to {to[0]}[{to[1]}]"
        )
