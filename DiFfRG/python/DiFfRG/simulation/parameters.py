"""`ParameterTree`: the runtime parameters of a simulation, mirroring its parameter file."""

import copy
import difflib
import json


class Unset:
    """A parameter without a value; it must be set before a run."""

    def __init__(self, cpp_type="double"):
        self.cpp_type = cpp_type

    def __repr__(self):
        return f"<unset {self.cpp_type}>"

    def __eq__(self, other):
        return isinstance(other, Unset) and other.cpp_type == self.cpp_type

    def __hash__(self):
        return hash(("Unset", self.cpp_type))


def _kind(value):
    """The kind of an undeclared entry, from its current value: bool, string, list or number."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "list"
    return "number"


def _as_list(path, value):
    """`value`, a (nested) list or tuple of bools, numbers and strings, as nested lists."""
    result = []
    for item in value:
        if isinstance(item, (list, tuple)):
            result.append(_as_list(path, item))
        elif isinstance(item, (bool, int, float, str)):
            result.append(item)
        else:
            raise TypeError(f"{path}: list entry {item!r} ({type(item).__name__}) is not a bool, number or string.")
    return result


def _convert(path, kind, new):
    """`new` as a value for the entry at `path` of the given kind: a C++ type (double, int, uint, bool, string)
    for declared parameters, "list" for arrays, or "number" for other numeric entries (DiFfRG's own defaults do
    not say whether a number is read as an integer)."""
    if isinstance(new, Unset):
        return new
    numeric = isinstance(new, (int, float)) and not isinstance(new, bool)
    if kind == "bool":
        if isinstance(new, bool):
            return new
    elif kind == "string":
        if isinstance(new, str):
            return new
    elif kind == "list":
        if isinstance(new, (list, tuple)):
            return _as_list(path, new)
    elif kind == "double":
        if numeric:
            return float(new)
    elif kind in ("int", "uint"):
        if numeric and float(new).is_integer() and (kind == "int" or new >= 0):
            return int(new)
    elif numeric:
        return new
    article = "an" if kind[0] in "aeiou" else "a"
    raise TypeError(f"{path} takes {article} {kind}; {new!r} ({type(new).__name__}) is not a valid value.")


def deep_merge(base, overlay):
    """A copy of nested dict `base` with the entries of `overlay` added or replaced."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class MissingParameter(KeyError):
    """A parameter path that does not exist."""

    def __str__(self):
        return self.args[0]


class ParameterSection:
    """One section of a ParameterTree: read and set entries as attributes, e.g. `section.T = 0.1`."""

    def __init__(self, data, path, types):
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_types", types)  # {path: C++ type} of the declared parameters

    def _key_error(self, key):
        close = difflib.get_close_matches(key, list(self._data), n=3)
        hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
        return MissingParameter(f"{self._path}/{key} does not exist.{hint} Entries: {', '.join(self._data)}.")

    def __getattr__(self, key):
        if key.startswith("__"):
            raise AttributeError(key)
        if key not in self._data:
            raise self._key_error(key)
        value = self._data[key]
        return ParameterSection(value, f"{self._path}/{key}", self._types) if isinstance(value, dict) else value

    def __setattr__(self, key, value):
        self.set(key, value)

    def __getitem__(self, key):
        return self.__getattr__(key)

    def __setitem__(self, key, value):
        self.set(key, value)

    def __contains__(self, key):
        return key in self._data

    def __dir__(self):
        return list(self._data)

    def __iter__(self):
        return iter(self._data)

    def set(self, key, value, *, create=False):
        """Set entry `key`. Existing entries keep their type; `create=True` adds a new entry."""
        path = f"{self._path}/{key}"
        if key not in self._data:
            if not create:
                raise self._key_error(key)
            self._data[key] = copy.deepcopy(value)
            return
        old = self._data[key]
        if isinstance(old, dict):
            if not isinstance(value, dict):
                raise TypeError(f"{path} is a section; set its entries instead.")
            section = ParameterSection(old, path, self._types)
            for k, v in value.items():
                section.set(k, v, create=create)
            return
        kind = self._types.get(path) or (old.cpp_type if isinstance(old, Unset) else _kind(old))
        self._data[key] = _convert(path, kind, value)

    def update(self, values=None, **kwargs):
        """Set several entries at once: `section.update(T=0.1, muq=0.2)` or with a (nested) dict."""
        for key, value in {**(values or {}), **kwargs}.items():
            self.set(key, value)

    def to_dict(self):
        return copy.deepcopy(self._data)

    def __repr__(self):
        return _format(self._data, self._path or "/")


def _format(data, title, indent=0):
    pad = "  " * indent
    lines = [f"{pad}[{title}]"] if indent == 0 else []
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            lines.append(_format(value, key, indent + 1))
        else:
            lines.append(f"{pad}{key} = {value!r}")
    return "\n".join(lines)


class ParameterTree(ParameterSection):
    """All runtime parameters of a simulation, as in its parameter file.

    Sections and entries are attributes: `params.physical.T = 0.1`, `params.timestepping.final_time = 5.`;
    paths work too: `params["/physical/T"]`. Setting an entry that does not exist is an error (use
    `set(path, value, create=True)` to add one). Numbers, bools, strings and lists do not mix, and declared model
    parameters keep their C++ type (a uint takes no -1 or 0.5). Entries shown as `<unset ...>` must be set
    before a run.

    Args:
        data: the nested dict of a parameter file.
        types: {path: C++ type} of declared parameters, e.g. {"/physical/N": "uint"}.
    """

    def __init__(self, data, types=None):
        super().__init__(copy.deepcopy(data), "", dict(types or {}))

    def _resolve(self, path):
        parts = [p for p in path.strip("/").split("/") if p]
        section = self
        for part in parts[:-1]:
            section = getattr(section, part)
            if not isinstance(section, ParameterSection):
                raise MissingParameter(f"{path}: {part} is not a section.")
        return section, parts[-1]

    def __getitem__(self, path):
        if "/" not in path:
            return getattr(self, path)
        section, key = self._resolve(path)
        return getattr(section, key)

    def __setitem__(self, path, value):
        self.set(path, value)

    def set(self, path, value, *, create=False):
        if "/" not in path:
            return super().set(path, value, create=create)
        section, key = self._resolve(path)
        section.set(key, value, create=create)

    def copy(self):
        return ParameterTree(self._data, self._types)

    def missing(self):
        """The paths of all entries without a value."""

        def walk(data, path):
            for key, value in data.items():
                if isinstance(value, dict):
                    yield from walk(value, f"{path}/{key}")
                elif isinstance(value, Unset):
                    yield f"{path}/{key}"

        return list(walk(self._data, ""))

    def to_json(self):
        """The tree as the JSON text of a DiFfRG parameter file; all entries must be set."""
        missing = self.missing()
        if missing:
            raise ValueError(f"Parameters without a value: {', '.join(missing)}.")
        return json.dumps(self._data, indent=2)

    def to_toml(self):
        """The tree as the text of a TOML parameter file; all entries must be set."""
        missing = self.missing()
        if missing:
            raise ValueError(f"Parameters without a value: {', '.join(missing)}.")
        return _toml(self._data)


def _toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"Cannot write {value!r} to TOML.")


def _toml(data, prefix=""):
    """TOML text of nested dict `data`, whose tables are named below `prefix`."""
    scalars = "".join(f"{k} = {_toml_value(v)}\n" for k, v in data.items() if not isinstance(v, dict))
    tables = []
    for key, value in data.items():
        if isinstance(value, dict):
            name = f"{prefix}.{key}" if prefix else key
            tables.append(f"[{name}]\n" + _toml(value, name))
    return "\n".join(([scalars] if scalars else []) + tables)
