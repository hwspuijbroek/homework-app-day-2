"""
Which connection failures are worth waiting for, and which are not.

The retry used to fire only for "endpoint has been disabled" — a Lakebase that
had auto-suspended. A connection that broke *while being made* was not retried
at all, so one dropped TLS handshake went straight to the caller as a 500. That
blocked a deploy: seven golden questions failed at once on a single
"SSL SYSCALL error: EOF detected", and nothing about the app had changed.

The other half matters just as much. Bad credentials do not get better by
waiting, and retrying them three times with backoff turns a clear error into a
slow one.
"""

import time

import psycopg2
import pytest

import lakebase


TRANSIENT = [
    "SSL SYSCALL error: EOF detected",
    "connection reset by peer",
    "connection refused",
    "timeout expired",
    "server closed the connection unexpectedly",
    "could not connect to server",
    "endpoint has been disabled",
    "Temporary failure in name resolution",
]

PERMANENT = [
    'password authentication failed for user "weerapp"',
    'database "weer" does not exist',
    'role "niemand" does not exist',
]


@pytest.fixture
def attempts(monkeypatch):
    """
    Count connection attempts, with the backoff removed.

    Sleeping through the real 5- and 10-second delays would make this suite
    thirty seconds slower for no extra confidence.
    """
    seen = []

    def counting_connect(message, succeed_on):
        def _connect(*args, **kwargs):
            seen.append(1)
            if len(seen) < succeed_on:
                raise psycopg2.OperationalError(message)
            return "een verbinding"
        return _connect

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    return seen, counting_connect, monkeypatch


@pytest.mark.parametrize("message", TRANSIENT)
def test_a_dropped_connection_is_tried_again(attempts, message):
    seen, factory, monkeypatch = attempts
    monkeypatch.setattr(psycopg2, "connect", factory(message, succeed_on=3))
    assert lakebase._connect() == "een verbinding"
    assert len(seen) == 3


@pytest.mark.parametrize("message", PERMANENT)
def test_a_wrong_password_is_not_tried_again(attempts, message):
    """Retrying this only makes a clear error a slow one."""
    seen, factory, monkeypatch = attempts
    monkeypatch.setattr(psycopg2, "connect", factory(message, succeed_on=99))
    with pytest.raises(psycopg2.OperationalError):
        lakebase._connect()
    assert len(seen) == 1


def test_it_gives_up_rather_than_retrying_for_ever(attempts):
    seen, factory, monkeypatch = attempts
    monkeypatch.setattr(psycopg2, "connect",
                        factory("SSL SYSCALL error: EOF detected", succeed_on=99))
    with pytest.raises(psycopg2.OperationalError):
        lakebase._connect(max_retries=3)
    assert len(seen) == 3


def test_a_connection_that_works_first_time_costs_nothing(attempts):
    seen, factory, monkeypatch = attempts
    monkeypatch.setattr(psycopg2, "connect", factory("irrelevant", succeed_on=1))
    assert lakebase._connect() == "een verbinding"
    assert len(seen) == 1
