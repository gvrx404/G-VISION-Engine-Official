//! Deferred structural changes applied in insertion order at a system boundary.
use crate::{Entity, World};

type Command = Box<dyn FnOnce(&mut World) -> bool + Send>;

#[derive(Default)]
pub struct CommandBuffer {
    commands: Vec<Command>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ApplyReport {
    pub applied: usize,
    pub skipped: usize,
}

impl CommandBuffer {
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Append another producer's commands in order. The source becomes empty.
    pub fn append(&mut self, other: &mut Self) {
        self.commands.append(&mut other.commands);
    }

    /// Discard queued commands while retaining storage for later reuse.
    pub fn clear(&mut self) {
        self.commands.clear();
    }

    pub fn spawn(&mut self, initialize: impl FnOnce(Entity, &mut World) + Send + 'static) {
        self.commands.push(Box::new(move |world| {
            let entity = world.spawn();
            initialize(entity, world);
            true
        }));
    }

    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: Entity, component: T) {
        self.commands.push(Box::new(move |world| world.insert(entity, component)));
    }

    /// Count unchanged values as skipped when applying the command.
    pub fn insert_if_changed<T: Send + Sync + PartialEq + 'static>(&mut self, entity: Entity, component: T) {
        self.commands.push(Box::new(move |world| world.insert_if_changed(entity, component) == Some(true)));
    }

    pub fn remove<T: Send + Sync + 'static>(&mut self, entity: Entity) {
        self.commands.push(Box::new(move |world| world.remove::<T>(entity).is_some()));
    }

    pub fn despawn(&mut self, entity: Entity) {
        self.commands.push(Box::new(move |world| world.despawn(entity)));
    }

    pub fn insert_resource<T: Send + Sync + 'static>(&mut self, value: T) {
        self.commands.push(Box::new(move |world| {
            world.insert_resource(value);
            true
        }));
    }

    pub fn remove_resource<T: Send + Sync + 'static>(&mut self) {
        self.commands.push(Box::new(|world| world.remove_resource::<T>().is_some()));
    }

    pub fn apply(&mut self, world: &mut World) -> ApplyReport {
        self.apply_budgeted(world, usize::MAX)
    }

    /// Apply at most `budget` commands in insertion order. Remaining commands
    /// stay queued for the next boundary. Use only where partial application
    /// is safe for the systems that consume these changes.
    pub fn apply_budgeted(&mut self, world: &mut World, budget: usize) -> ApplyReport {
        let mut report = ApplyReport::default();
        let count = budget.min(self.commands.len());
        for command in self.commands.drain(..count) {
            if command(world) {
                report.applied += 1;
            } else {
                report.skipped += 1;
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn budgeted_commands_preserve_pending_order() {
        let mut world = World::new();
        let entity = world.spawn();
        let mut commands = CommandBuffer::default();
        commands.insert(entity, 1u32);
        commands.remove::<u32>(entity);
        commands.insert(entity, 2u32);
        assert_eq!(commands.apply_budgeted(&mut world, 0), ApplyReport::default());
        assert_eq!(commands.apply_budgeted(&mut world, 1).applied, 1);
        assert_eq!(world.get::<u32>(entity), Some(&1));
        assert_eq!(commands.len(), 2);
        assert_eq!(commands.apply_budgeted(&mut world, 5).applied, 2);
        assert_eq!(world.get::<u32>(entity), Some(&2));
        assert!(commands.is_empty());
    }
    use super::*;

    #[test]
    fn conditional_commands_skip_equal_values() {
        let mut world = World::new();
        let entity = world.spawn();
        let mut commands = CommandBuffer::default();
        commands.insert_if_changed(entity, 5u32);
        commands.insert_if_changed(entity, 5u32);
        commands.insert_if_changed(entity, 6u32);
        assert_eq!(commands.apply(&mut world), ApplyReport { applied: 2, skipped: 1 });
        assert_eq!(world.get::<u32>(entity), Some(&6));
    }

    #[test]
    fn merging_producers_preserves_command_order() {
        let mut world = World::new();
        let entity = world.spawn();
        let (mut first, mut second) = (CommandBuffer::default(), CommandBuffer::default());
        first.insert(entity, 1u32);
        second.remove::<u32>(entity);
        second.insert(entity, 2u32);
        first.append(&mut second);
        assert!(second.is_empty());
        assert_eq!(first.len(), 3);
        assert_eq!(first.apply(&mut world), ApplyReport { applied: 3, skipped: 0 });
        assert_eq!(world.get::<u32>(entity), Some(&2));
        assert!(first.is_empty());
    }

    #[test]
    fn commands_apply_in_order_and_skip_dead_entities() {
        let mut world = World::new();
        let entity = world.spawn();
        let mut commands = CommandBuffer::default();
        commands.insert(entity, 7u32);
        commands.remove::<u32>(entity);
        commands.despawn(entity);
        commands.insert(entity, 9u32);
        commands.spawn(|e, world| {
            world.insert(e, 42u64);
        });
        assert!(world.is_alive(entity));
        assert_eq!(commands.apply(&mut world), ApplyReport { applied: 4, skipped: 1 });
        assert!(!world.is_alive(entity));
        assert_eq!(world.components::<u64>().count(), 1);
        assert_eq!(commands.apply(&mut world), ApplyReport::default());
    }
}
