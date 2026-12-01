import builtins
import warnings
import weakref
from collections.abc import Iterable

import sqlalchemy as sa
from sqlalchemy.ext.hybrid import Comparator, hybrid_property
from sqlalchemy.orm import Session, object_session

from .exceptions import ImproperlyConfigured
from .functions import get_primary_keys, identity


# Pending generic-relationship links keyed by the parent instance. Each
# value is the set of GenericRelationships whose assigned target did not
# have a primary key at assignment time. The flush coordinator fills the
# association columns from the generated primary keys before the parent
# rows are inserted. Weak keys keep parent instances from being retained
# after they are garbage collected.
_pending_links = weakref.WeakKeyDictionary()

# Per-session re-entrancy guard for the flush coordinator. A scoped flush
# of a pending target triggers ``before_flush`` again; the guard keeps the
# outer coordination pass from recursing into the same link.
_flush_guard = weakref.WeakKeyDictionary()


def _flush_scoped(session, objects):
    """Flush only ``objects`` so their primary keys are generated early.

    The ``objects`` argument of :meth:`Session.flush` is deprecated in
    SQLAlchemy 2.1; the warning is suppressed for this deliberate narrow
    use. When called from within an active flush the public re-entrancy
    guard rejects the call, in which case the same scoped flush is driven
    through the session implementation.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', sa.exc.SADeprecationWarning)
        try:
            session.flush(objects)
        except sa.exc.InvalidRequestError:
            session._flush(objects)


def _process_pending_links(session):
    """Fill every pending generic link bound to ``session``.

    Runs both before commit and before flush. The guard makes the pass
    re-entrant-safe: flushing a pending target scoped to itself triggers
    ``before_flush`` again, and the nested pass is a no-op.
    """
    if _flush_guard.get(session, 0):
        return
    _flush_guard[session] = 1
    try:
        for obj, relationships in list(_pending_links.items()):
            if object_session(obj) is not session:
                continue
            for relationship in list(relationships):
                if obj.__dict__.get(relationship.pending_key):
                    relationship._flush_pending(session, obj)
                if not obj.__dict__.get(relationship.pending_key):
                    relationships.discard(relationship)
            if not relationships:
                _pending_links.pop(obj, None)
    finally:
        _flush_guard[session] = 0


@sa.event.listens_for(Session, 'before_commit')
def _resolve_pending_generic_relationships_before_commit(session):
    # Commit's flush loop may otherwise consider the session clean when a
    # pending re-assignment only changed the cached target (the association
    # columns were deliberately left untouched); drain the queue here so
    # the columns are populated and the parent becomes dirty before the
    # commit flush.
    _process_pending_links(session)


@sa.event.listens_for(Session, 'before_flush')
def _resolve_pending_generic_relationships_before_flush(
    session, flush_context, instances
):
    _process_pending_links(session)


class GenericComparator(Comparator):
    def __init__(self, relationship, cls):
        self.relationship = relationship
        self.cls = cls

    def __clause_element__(self):
        raise NotImplementedError(
            'A generic relationship can only be compared against a model '
            'instance or with is_type().'
        )

    def __eq__(self, other):
        discriminator, _ids = self.relationship._attributes(self.cls)
        q = discriminator == type(other).__name__
        pairs = self.relationship._pair_id_keys(self.cls, type(other))
        for (event_key, _pk_key), value in zip(pairs, identity(other)):
            column = getattr(self.cls, event_key)
            q &= column == value
        return q

    def __ne__(self, other):
        return ~(self == other)

    def is_type(self, other):
        discriminator, _ = self.relationship._attributes(self.cls)
        class_names = [
            mapper.class_.__name__ for mapper in sa.inspect(other).self_and_descendants
        ]
        return discriminator.in_(class_names)


class GenericRelationship:
    """A generic form of the relationship property.

    Creates a 1 to many relationship between the parent model
    and any other models using a discriminator (the class name).

    Implemented as a hybrid property on top of the discriminator and id
    attributes, so it only relies on public SQLAlchemy APIs.

    :param discriminator:
        Field to discriminate which model we are referring to.
    :param id:
        Field to point to the model we are referring to.
    """

    def __init__(self, discriminator, id):
        self.discriminator = discriminator
        if isinstance(id, Iterable) and not isinstance(id, str):
            self.ids = list(id)
        else:
            self.ids = [id]
        # Key for caching the assigned target object on the instance dict.
        self.cache_key = f'_generic_relationship_{builtins.id(self)}'
        # Key holding the snapshot of the association column values at the
        # time the relationship was assigned (in configured id-key order).
        self.snapshot_key = f'_generic_relationship_snapshot_{builtins.id(self)}'
        # Marker set when the assigned target has no primary key yet, so the
        # association columns are filled by the flush coordinator.
        self.pending_key = f'_generic_relationship_pending_{builtins.id(self)}'

    def _key(self, cls, column):
        if isinstance(column, str):
            return column
        if isinstance(column, hybrid_property):
            return column.__name__
        try:
            return sa.inspect(cls).mapper.get_property_by_column(column).key
        except sa.orm.exc.UnmappedColumnError:
            raise ImproperlyConfigured(
                f'Could not find generic relationship attribute for {column!r}.'
            )

    def _keys(self, cls):
        return (
            self._key(cls, self.discriminator),
            [self._key(cls, column) for column in self.ids],
        )

    def _attributes(self, cls):
        discriminator, ids = self._keys(cls)
        return getattr(cls, discriminator), [getattr(cls, key) for key in ids]

    def _column_for_key(self, cls, key):
        """Return the mapped ``Column`` behind an attribute key, if any."""
        try:
            attribute = getattr(cls, key)
        except AttributeError:
            return None
        columns = getattr(getattr(attribute, 'property', None), 'columns', None)
        if columns:
            return columns[0]
        if isinstance(attribute, sa.Column):
            return attribute
        return None

    @staticmethod
    def _name_match_score(event_key, event_name, pk_key, pk_name):
        if event_key == pk_key or event_name == pk_name:
            return 3
        if event_key == pk_name or event_name == pk_key:
            return 3
        # Conventional ``object_id`` / ``object_code`` style naming points at
        # the ``id`` / ``code`` primary key of the target model.
        for token in (pk_key, pk_name):
            if token and (
                event_key.endswith('_' + token) or event_name.endswith('_' + token)
            ):
                return 1
        return 0

    def _pair_id_keys(self, cls, target_class):
        """Pair configured id attributes of ``cls`` with target primary keys.

        The returned list is ordered by the target's primary-key order, the
        same order in which :func:`identity` yields the primary key values
        (see ``sqlalchemy_utils.functions.orm.identity``). Name matching
        aligns columns whose names correspond (for example a shared
        ``transaction_id``); the remaining columns are paired positionally
        in the configured order, which is the documented composite-key
        contract.

        :return: list of ``(event_attribute_key, target_pk_attribute_key)``
        """
        event_keys = self._keys(cls)[1]
        pk_items = list(get_primary_keys(target_class).items())

        event_info = [
            {
                'index': index,
                'key': key,
                'name': getattr(self._column_for_key(cls, key), 'name', None) or key,
            }
            for index, key in enumerate(event_keys)
        ]
        pk_info = [
            {
                'index': index,
                'key': pk_key,
                'name': getattr(pk_column, 'name', None) or pk_key,
            }
            for index, (pk_key, pk_column) in enumerate(pk_items)
        ]

        pairs_by_pk = {}
        used_events = set()
        matches = []
        for event in event_info:
            for pk in pk_info:
                score = self._name_match_score(
                    event['key'], event['name'], pk['key'], pk['name']
                )
                if score:
                    matches.append((score, event['index'], pk['index']))

        for _score, event_index, pk_index in sorted(matches, reverse=True):
            if event_index in used_events or pk_index in pairs_by_pk:
                continue
            used_events.add(event_index)
            pairs_by_pk[pk_index] = event_keys[event_index]

        unused_event_keys = [
            key for index, key in enumerate(event_keys) if index not in used_events
        ]
        unused_pk_indexes = [
            pk['index'] for pk in pk_info if pk['index'] not in pairs_by_pk
        ]
        for event_key, pk_index in zip(unused_event_keys, unused_pk_indexes):
            pairs_by_pk[pk_index] = event_key

        return [
            (pairs_by_pk[pk_index], pk_info[pk_index]['key'])
            for pk_index in sorted(pairs_by_pk)
        ]

    def _target_class(self, cls, discriminator):
        for mapper in sa.inspect(cls).registry.mappers:
            if mapper.class_.__name__ == discriminator:
                return mapper.class_

    def get(self, obj):
        discriminator_key, id_keys = self._keys(type(obj))
        discriminator = getattr(obj, discriminator_key)
        current_ids = tuple(getattr(obj, key) for key in id_keys)

        # Return the object assigned to this relationship as long as the
        # discriminator and the association columns still hold the snapshot
        # captured at assignment time. Manually changing the id columns
        # changes ``current_ids`` and invalidates the cache.
        cached = obj.__dict__.get(self.cache_key)
        snapshot = obj.__dict__.get(self.snapshot_key)
        if (
            cached is not None
            and type(cached).__name__ == discriminator
            and snapshot is not None
            and current_ids == snapshot
        ):
            return cached

        # Use the session the object is bound to in order to perform
        # a lazy query for the target.
        session = object_session(obj)
        if session is None:
            return None

        target_class = self._target_class(type(obj), discriminator)
        if target_class is None:
            # Unknown discriminator; return nothing.
            return None

        # ``session.get`` expects the identity tuple in the target mapper's
        # primary-key order, so align the configured columns by name before
        # handing the values over.
        pairs = self._pair_id_keys(type(obj), target_class)
        values = {key: getattr(obj, key) for key in id_keys}
        identity_values = tuple(values[event_key] for event_key, _pk_key in pairs)
        return session.get(target_class, identity_values)

    def set(self, obj, value):
        discriminator_key, id_keys = self._keys(type(obj))
        obj.__dict__[self.cache_key] = value

        if value is None:
            # Nullify relationship args
            for key in id_keys:
                setattr(obj, key, None)
            setattr(obj, discriminator_key, None)
            obj.__dict__.pop(self.snapshot_key, None)
            obj.__dict__.pop(self.pending_key, None)
            _pending_links.get(obj, set()).discard(self)
            if not _pending_links.get(obj):
                _pending_links.pop(obj, None)
        else:
            setattr(obj, discriminator_key, type(value).__name__)

            pairs = self._pair_id_keys(type(obj), type(value))
            pk_values = [getattr(value, pk_key) for _event_key, pk_key in pairs]

            pending = False
            for (event_key, _pk_key), pk_value in zip(pairs, pk_values):
                if pk_value is None:
                    # The target has no primary key yet (for example an
                    # autoincrement id before its flush). Do not write NULL
                    # into the association column; the flush coordinator
                    # fills it once the target has been persisted.
                    pending = True
                    continue
                setattr(obj, event_key, pk_value)

            # Record the column values as they are at assignment time so the
            # cache can detect later manual changes to the id columns.
            obj.__dict__[self.snapshot_key] = tuple(
                getattr(obj, key) for key in id_keys
            )
            if pending:
                obj.__dict__[self.pending_key] = True
                _pending_links.setdefault(obj, set()).add(self)
            else:
                obj.__dict__.pop(self.pending_key, None)
                _pending_links.get(obj, set()).discard(self)
                if not _pending_links.get(obj):
                    _pending_links.pop(obj, None)

    def _flush_pending(self, session, obj):
        """Fill association columns for a link assigned before its target
        had a primary key.
        """
        _discriminator_key, id_keys = self._keys(type(obj))
        target = obj.__dict__.get(self.cache_key)
        if target is None:
            obj.__dict__.pop(self.pending_key, None)
            return

        target_class = type(target)
        target_session = object_session(target)
        if target_session is None:
            # Persist the referenced object as part of the same object graph.
            session.add(target)
        elif target_session is not session:
            # The target belongs to another session; there is nothing this
            # flush can do to generate its identity.
            pass

        pairs = self._pair_id_keys(type(obj), target_class)
        pk_values = [getattr(target, pk_key) for _event_key, pk_key in pairs]

        if any(pk_value is None for pk_value in pk_values):
            # Insert the target first so its primary key is available before
            # the parent row is inserted in the enclosing flush.
            _flush_scoped(session, [target])
            pk_values = [getattr(target, pk_key) for _event_key, pk_key in pairs]

        if any(pk_value is None for pk_value in pk_values):
            # Still no identity (e.g. target bound to another session); leave
            # the marker in place so a later flush can retry.
            return

        for (event_key, _pk_key), pk_value in zip(pairs, pk_values):
            setattr(obj, event_key, pk_value)

        obj.__dict__[self.snapshot_key] = tuple(getattr(obj, key) for key in id_keys)
        obj.__dict__.pop(self.pending_key, None)

    def comparator(self, cls):
        return GenericComparator(self, cls)


def generic_relationship(discriminator, id, doc=None):
    relationship = GenericRelationship(discriminator, id)
    prop = hybrid_property(
        relationship.get,
        relationship.set,
        custom_comparator=relationship.comparator,
    )
    prop.__doc__ = doc
    return prop
