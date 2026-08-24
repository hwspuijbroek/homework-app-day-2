

def test_a_dead_connection_is_replaced_before_the_caller_sees_it(monkeypatch):
    """
    `_connect` retries a *refused* connection, but one that Lakebase drops while
    idle fails later, inside the caller's query, with "SSL SYSCALL error: EOF
    detected" — observed in the log while a browser check timed out. The caller
    cannot sensibly handle that; one cheap round-trip here can.
    """
    import psycopg2

    import lakebase

    class DeadCursor:
        def execute(self, *a):
            raise psycopg2.OperationalError("SSL SYSCALL error: EOF detected")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class LiveCursor:
        def execute(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Conn:
        def __init__(self, alive):
            self.alive = alive
            self.closed = False

        def cursor(self, *a, **kw):
            return LiveCursor() if self.alive else DeadCursor()

        def close(self):
            self.closed = True

    handed_out = [Conn(alive=False), Conn(alive=True)]
    made = list(handed_out)
    monkeypatch.setattr(lakebase, "_connect", lambda *a, **kw: handed_out.pop(0))

    with lakebase.get_connection() as conn:
        assert conn is made[1], "de dode verbinding werd doorgegeven"

    assert made[0].closed, "de dode verbinding is niet opgeruimd"


def test_connections_are_kept_alive(monkeypatch):
    """
    Without TCP keepalives an idle connection is dropped by the network long
    before Postgres notices it, which is how the error above arrives.
    """
    import lakebase

    captured = {}

    def fake_connect(url, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(lakebase.psycopg2, "connect", fake_connect)
    monkeypatch.setattr(lakebase, "_lakebase_url", lambda: "postgresql://x/y")

    lakebase._connect()

    assert captured.get("keepalives") == 1
    assert captured.get("keepalives_idle")
    assert captured.get("connect_timeout")
