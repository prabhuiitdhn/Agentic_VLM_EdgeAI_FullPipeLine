"""Coordinator = the SUPERVISOR. Turns a task into jobs, collects decisions, triggers the critic, declares completion.

It owns no domain knowledge: it only knows the workflow. (Supervisor/worker pattern.)
"""
from __future__ import annotations

from mamoe.blackboard import Blackboard
from mamoe.bus import Agent
from mamoe.messages import Message, Perf


class Coordinator(Agent):
    def __init__(self, name: str, board: Blackboard, router: str = "router", critic: str = "critic") -> None:
        super().__init__(name)
        self.board, self.router, self.critic = board, router, critic
        self.pending_jobs: set[str] = set()
        self.region_jobs: dict[int, set[str]] = {}
        self.pending_reviews: set[int] = set()
        self.finished = False

    def handle(self, msg: Message) -> None:
        if msg.perf is Perf.TASK:
            aspects = msg.content["aspects"]
            for region in self.board.regions.values():
                for aspect in aspects:
                    job = f"{region.id}:{aspect}"
                    self.pending_jobs.add(job)
                    self.region_jobs.setdefault(region.id, set()).add(job)
                    self.send(self.router, Perf.REQUEST, "route", {"job": job, "region_id": region.id, "aspect": aspect}, reply_to=msg.id)
            if not self.pending_jobs:
                self.finished = True
        elif msg.perf is Perf.DECISION:
            d = msg.content["decision"]
            self.board.decisions[(d.region_id, d.aspect)] = d
            job = msg.content["job"]
            self.pending_jobs.discard(job)
            self.region_jobs[d.region_id].discard(job)
            if not self.region_jobs[d.region_id]:
                self.pending_reviews.add(d.region_id)
                self.send(self.critic, Perf.REQUEST, "review", {"region_id": d.region_id}, reply_to=msg.id)
        elif msg.perf is Perf.DONE:
            self.pending_reviews.discard(msg.content["region_id"])
            if not self.pending_jobs and not self.pending_reviews:
                self.finished = True
