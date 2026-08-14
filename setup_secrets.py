"""
One-time setup script: creates the Databricks secret scope and stores the
Massive API key. Run this locally (with the Databricks CLI configured) or
from a notebook - never commit the resulting secret value anywhere.

Usage:
    python setup_secrets.py
"""
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import workspace
import getpass

w = WorkspaceClient()

#w.secrets.create_scope(scope="massive")
#w.secrets.put_secret(
#    scope="massive",
#    key="api-key",
#    string_value=getpass.getpass("Paste your Massive API key: ")
#)

#w.secrets.create_scope(scope="openweathermap")
w.secrets.put_secret(
    scope="openweathermap",
    key="openweathermap-api-key",
    string_value=getpass.getpass("Paste your OpenWeatherMap API key: ")
)

w.secrets.put_acl(
    scope="openweathermap",
    principal="users",
    permission=workspace.AclPermission.READ,
)

w.secrets.put_acl(
    scope="openweathermap",
    principal="users",
    permission=workspace.AclPermission.READ,
)
