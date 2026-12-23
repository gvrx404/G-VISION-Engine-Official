//! Release soak entry point. Uses the same traversal and accepts its arguments.
#[path = "traverse_world.rs"]
mod traversal;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    traversal::main()
}
