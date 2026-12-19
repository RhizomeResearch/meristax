"""Shared pytest configuration and support-module import root."""

import socket

import pytest


@pytest.fixture
def offline_example(monkeypatch):
    def deny_connection(sock, address):
        raise AssertionError(f"network access from an offline example: {address!r}")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(socket.socket, "connect", deny_connection)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_connection)
