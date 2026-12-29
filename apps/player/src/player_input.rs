use eframe::egui;
use glam::Vec3;

#[derive(Debug, PartialEq)]
pub struct CharacterControls {
    pub wish_direction: Vec3,
    pub run: bool,
    pub crouch: bool,
    pub jump: bool,
    pub brace_left: bool,
    pub brace_right: bool,
}

pub fn sample(ctx: &egui::Context, yaw: f32) -> CharacterControls {
    let keyboard_allowed = !ctx.egui_wants_keyboard_input();
    let (forward, backward, left, right, run, crouch, jump, brace_left, brace_right) = ctx.input(|input| {
        (
            input.key_down(egui::Key::W),
            input.key_down(egui::Key::S),
            input.key_down(egui::Key::A),
            input.key_down(egui::Key::D),
            input.modifiers.shift,
            input.key_down(egui::Key::C),
            input.key_pressed(egui::Key::Space),
            input.key_down(egui::Key::Q),
            input.key_down(egui::Key::E),
        )
    });
    let pressed = |value| if value { 1.0 } else { 0.0 };
    let (forward_axis, right_axis) = super::camera_planar_axes(yaw);
    let wish_direction = if keyboard_allowed {
        forward_axis * (pressed(forward) - pressed(backward)) + right_axis * (pressed(right) - pressed(left))
    } else {
        Vec3::ZERO
    };
    CharacterControls {
        wish_direction: wish_direction.clamp_length_max(1.0),
        run: run && keyboard_allowed,
        crouch: crouch && keyboard_allowed,
        jump: jump && keyboard_allowed,
        brace_left: brace_left && keyboard_allowed,
        brace_right: brace_right && keyboard_allowed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_play_keys_reach_the_character_controls() {
        let context = egui::Context::default();
        let keys = [egui::Key::W, egui::Key::D, egui::Key::C, egui::Key::Space, egui::Key::Q, egui::Key::E];
        let mut events = vec![egui::Event::ModifiersChanged(egui::Modifiers::SHIFT)];
        events.extend(keys.into_iter().map(|key| egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::SHIFT,
        }));
        let input = egui::RawInput { events, ..Default::default() };
        let mut controls = None;
        let output = context.run_ui(input, |ui| controls = Some(sample(ui.ctx(), 0.0)));
        output.drop_without_applying_deltas();

        let controls = controls.expect("egui should sample the play input during its frame");
        assert!(controls.wish_direction.x > 0.0 && controls.wish_direction.z < 0.0);
        assert!((controls.wish_direction.length() - 1.0).abs() < f32::EPSILON);
        assert!(controls.run);
        assert!(controls.crouch);
        assert!(controls.jump);
        assert!(controls.brace_left);
        assert!(controls.brace_right);
    }
}
