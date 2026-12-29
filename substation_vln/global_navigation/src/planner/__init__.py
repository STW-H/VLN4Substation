"""Shared entry point for route planning."""

from .global_planner import PlannedRoute, plan_route

__all__ = ["PlannedRoute", "plan_route"]
