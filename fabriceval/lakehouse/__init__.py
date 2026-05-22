"""Fabric connectivity and Delta persistence layer."""

from fabriceval.lakehouse.connector import FabricConnector
from fabriceval.lakehouse.delta_writer import DeltaWriter
from fabriceval.lakehouse.schema import SchemaInspector

__all__ = ["FabricConnector", "DeltaWriter", "SchemaInspector"]
