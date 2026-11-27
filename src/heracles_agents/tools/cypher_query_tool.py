import re

from neo4j import READ_ACCESS
from heracles.query_interface import Neo4jWrapper

from heracles_agents.dsg_interfaces import HeraclesDsgInterface
from heracles_agents.tool_calling.tool_description import FunctionParameter, ToolDescription
from heracles_agents.tool_calling.registry import ToolRegistry, register_tool

import logging
logger = logging.getLogger(__name__)


class CypherQueryResult(str):
    """String-compatible tool result with execution evidence for evaluation."""

    def __new__(cls, value, *, rows=None, executable=True, error=None):
        instance = super().__new__(cls, value)
        instance.rows = rows
        instance.executable = executable
        instance.error = error
        return instance


# Do not allow procedures, external imports, database switches, or multiple
# statements. EXPLAIN additionally checks the server's query classification.
_CYPHER_TOKENS = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|`(?:[^`]|``)*`|[A-Za-z_][A-Za-z_0-9]*|//|/\*|[;\\'"`]""")
_BLOCKED_TOKENS = {
    "ALTER", "CALL", "CREATE", "DELETE", "DENY", "DETACH", "DROP", "EXPLAIN",
    "FOREACH", "GRANT", "INSERT", "LOAD", "MERGE", "PROFILE", "REMOVE",
    "RENAME", "REVOKE", "SET", "SHOW", "START", "STOP", "TERMINATE", "USE",
    "//", "/*", ";", "\\", "'", '"', "`",
}


def read_scene_query(db, cypher_string):
    if not isinstance(cypher_string, str) or not 1 <= len(cypher_string) <= 8000:
        raise ValueError("Expected one Cypher query of up to 8000 characters.")
    if any(token.upper() in _BLOCKED_TOKENS for token in _CYPHER_TOKENS.findall(cypher_string)):
        raise ValueError("Use a single read-only Cypher query without procedures or comments.")
    with db.driver.session(database=db.db_name, default_access_mode=READ_ACCESS) as session:
        with session.begin_transaction(timeout=5) as tx:
            if tx.run(f"EXPLAIN {cypher_string}").consume().query_type != "r":
                raise ValueError("Neo4j did not classify the query as read-only.")
            result = tx.run(cypher_string)
            records = result.fetch(51)
            if len(records) > 50:
                raise ValueError("The query returned over 50 rows. Use aggregation or a smaller LIMIT.")
            rows = [dict(record) for record in records]
            tx.rollback()
            return rows


def query_db(cypher_string, dsgdb_conf: HeraclesDsgInterface = None):
    if dsgdb_conf is None:
        raise ValueError(
            "query_db called with dsgdb_conf=None. Did you forget to bind the config to the tool?"
        )
    with Neo4jWrapper(
        dsgdb_conf.uri,
        (
            dsgdb_conf.username.get_secret_value(),
            dsgdb_conf.password.get_secret_value(),
        ),
        atomic_queries=True,
        print_profiles=False,
    ) as db:
        if dsgdb_conf.n_object_verification is not None:
            v = db.query("MATCH (n: Object) RETURN COUNT(*) as count")
            count = v[0]["count"]
            assert count == dsgdb_conf.n_object_verification, (
                f"Connected database has {count} objects ({dsgdb_conf.n_object_verification} expected)"
            )
        try:
            rows = (read_scene_query(db, cypher_string) if dsgdb_conf.read_only
                    else db.query(cypher_string))
            if dsgdb_conf.read_only and len(str(rows)) > 16000:
                raise ValueError("Return selected properties or use a smaller LIMIT.")
            return CypherQueryResult(str(rows), rows=rows, executable=True)
        except Exception as ex:
            # Keep returning the error to the agent so it can repair its query, while
            # retaining a machine-readable failure flag for benchmark validation.
            logger.debug("Cypher query failed: %s", ex)
            return CypherQueryResult(
                str(ex), rows=None, executable=False, error=f"{type(ex).__name__}: {ex}"
            )


def bind_query_db(dsgdb_conf: HeraclesDsgInterface):
    def run_cypher_query(cypher_string):
        return query_db(cypher_string, dsgdb_conf=dsgdb_conf)

    return run_cypher_query


cypher_tool = ToolDescription(
    name="run_cypher_query",
    description="An interface for running Cypher queries on a Neo4j database containing a 3D Scene Graph.",
    parameters=[
        FunctionParameter("cypher_string", str, "Your Cypher query"),
    ],
    function=query_db,
)

register_tool(cypher_tool)
logger.debug(f"Registered tools: {ToolRegistry.registered_tool_summary()}")
