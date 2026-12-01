import pytest
import sqlalchemy as sa

from sqlalchemy_utils import generic_relationship


@pytest.fixture
def User(Base):
    class User(Base):
        __tablename__ = 'pending_user'
        id = sa.Column(sa.Integer, autoincrement=True, primary_key=True)
        name = sa.Column(sa.Unicode(255))

    return User


@pytest.fixture
def Event(Base):
    class Event(Base):
        __tablename__ = 'pending_event'
        id = sa.Column(sa.Integer, primary_key=True)

        object_type = sa.Column(sa.Unicode(255))
        object_id = sa.Column(sa.Integer, nullable=False)

        object = generic_relationship(object_type, object_id)

    return Event


@pytest.fixture
def NullableEvent(Base):
    class NullableEvent(Base):
        __tablename__ = 'nullable_event'
        id = sa.Column(sa.Integer, primary_key=True)

        object_type = sa.Column(sa.Unicode(255))
        object_id = sa.Column(sa.Integer, nullable=True)

        object = generic_relationship(object_type, object_id)

    return NullableEvent


@pytest.fixture
def CompositeUser(Base):
    class CompositeUser(Base):
        __tablename__ = 'pending_composite_user'
        id = sa.Column(sa.Integer, primary_key=True)
        code = sa.Column(sa.Integer, primary_key=True)

        def __init__(self, id, code):
            self.id = id
            self.code = code

    return CompositeUser


@pytest.fixture
def ReversedCompositeEvent(Base):
    class ReversedCompositeEvent(Base):
        __tablename__ = 'reversed_composite_event'
        id = sa.Column(sa.Integer, primary_key=True)

        object_type = sa.Column(sa.Unicode(255))
        object_code = sa.Column(sa.Integer, nullable=False)
        object_id = sa.Column(sa.Integer, nullable=False)

        # Configured in reverse of the target primary-key order
        # (target PK order is id, code).
        object = generic_relationship(object_type, (object_code, object_id))

    return ReversedCompositeEvent


@pytest.fixture
def init_models(User, Event, NullableEvent, CompositeUser, ReversedCompositeEvent):
    pass


class TestPendingObjectGraph:
    def test_assign_unflushed_object_graph(self, session, User, Event):
        user = User(name='alice')
        event = Event(object=user)

        # The assignment-time snapshot keeps the assigned object cached even
        # though the target has no primary key yet.
        assert event.object is user

        session.add(user)
        session.add(event)
        session.commit()

        assert user.id is not None
        assert event.object_id == user.id
        assert event.object_type == 'User'
        assert event.object == user

        session.expire_all()
        reloaded = session.query(Event).one()
        assert reloaded.object_id == user.id
        assert reloaded.object_type == 'User'
        assert reloaded.object == user
        assert reloaded.object.name == 'alice'

    def test_assign_unflushed_object_with_only_event_added(self, session, User, Event):
        user = User(name='bob')
        event = Event(object=user)

        session.add(event)
        session.commit()

        assert user.id is not None
        assert event.object_id == user.id
        assert session.query(User).one() is user
        assert event.object == user

    def test_fill_happens_before_flush(self, session, User, Event):
        user = User()
        event = Event(object=user)

        session.add_all([user, event])
        session.flush()

        assert user.id is not None
        assert event.object_id == user.id
        assert event.object == user

        session.commit()
        assert session.query(Event).one().object == user

    def test_nullable_column_stores_real_identifier(self, session, User, NullableEvent):
        user = User()
        event = NullableEvent(object=user)

        session.add_all([user, event])
        session.commit()

        assert event.object_id == user.id
        row = session.execute(
            sa.select(NullableEvent.object_id).where(NullableEvent.id == event.id)
        ).scalar_one()
        assert row == user.id

    def test_manual_column_change_invalidates_snapshot_cache(
        self, session, User, Event
    ):
        user1 = User(name='one')
        user2 = User(name='two')
        session.add_all([user1, user2])
        session.commit()

        event = Event(object=user1)
        session.add(event)
        session.commit()

        event.object_id = user2.id
        assert event.object is user2

        session.commit()
        session.expunge(event)
        reloaded = session.query(Event).one()
        assert reloaded.object == user2

    def test_reassign_to_unflushed_target(self, session, User, Event):
        user1 = User()
        session.add(user1)
        session.commit()

        event = Event(object=user1)
        session.add(event)
        session.commit()

        user2 = User(name='two')
        event.object = user2

        session.commit()

        assert user2.id is not None
        assert event.object_id == user2.id
        assert event.object == user2

        session.expire_all()
        assert session.query(Event).one().object == user2

    def test_composite_keys_reversed_config_order(
        self, session, CompositeUser, ReversedCompositeEvent
    ):
        user = CompositeUser(id=10, code=20)
        session.add(user)
        session.commit()

        event = ReversedCompositeEvent(object=user)

        # Name alignment routes the values to the correctly named columns
        # despite the reversed configuration order.
        assert event.object_id == 10
        assert event.object_code == 20
        assert event.object_type == 'CompositeUser'

        session.add(event)
        session.commit()

        assert event.object == user

        session.expire_all()
        reloaded = session.query(ReversedCompositeEvent).one()
        assert reloaded.object_id == 10
        assert reloaded.object_code == 20
        assert reloaded.object == user

    def test_composite_reversed_query_comparison(
        self, session, CompositeUser, ReversedCompositeEvent
    ):
        user1 = CompositeUser(id=1, code=1)
        user2 = CompositeUser(id=2, code=2)
        session.add_all([user1, user2])
        session.commit()

        event = ReversedCompositeEvent(object=user1)
        session.add(event)
        session.commit()

        assert (
            session.query(ReversedCompositeEvent)
            .filter(ReversedCompositeEvent.object == user1)
            .one()
            is event
        )
        assert (
            session.query(ReversedCompositeEvent)
            .filter(ReversedCompositeEvent.object == user2)
            .first()
            is None
        )

    def test_composite_graph_with_pending_target(
        self, session, CompositeUser, ReversedCompositeEvent
    ):
        # Primary keys are assigned on construction but the object has not
        # been flushed; the assignment must still write the columns immediately
        # because the identity is complete.
        user = CompositeUser(id=3, code=4)
        event = ReversedCompositeEvent(object=user)

        assert event.object_id == 3
        assert event.object_code == 4

        session.add_all([user, event])
        session.commit()

        assert event.object == user
        session.expire_all()
        assert session.query(ReversedCompositeEvent).one().object == user
