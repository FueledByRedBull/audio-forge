// An on/off switch with its caption (`text`). The state is the model's `on`; see ModelButton.
import QtQuick

ModelButton {
    id: toggle
    // Colors follow this rather than `enabled`, so a row can own the click.
    property bool live: enabled
    // The track is smaller than the hit target, which stays 24 px high.
    implicitHeight: 24
    implicitWidth: track.width + (label.text === "" ? 0 : label.implicitWidth + 10)
    Accessible.role: Accessible.CheckBox
    background: null
    contentItem: Item {
        Rectangle {
            id: track
            width: 30
            height: 18
            radius: 9
            y: (parent.height - height) / 2
            // On is a filled light track, off an outline: the two differ by more than color.
            color: !toggle.live ? (Look.t.highContrast ? Look.t.action_disabled : Look.t.control_surface_alt)
                   : toggle.on ? Look.t.switch_on : "transparent"
            // Held down, the track's edge thickens: a press cue that does not move, so it stays
            // under reduced motion.
            border.width: toggle.live && toggle.pressed ? 2
                          : (!toggle.live || !toggle.on) ? 1 : 0
            border.color: !toggle.live ? (Look.t.highContrast ? Look.t.action_disabled_border : Look.t.border_strong)
                          : toggle.on ? Look.t.app_surface : Look.t.control_edge
            Behavior on color { ColorAnimation { duration: Look.t.motionSwitch } }
            Rectangle {
                objectName: "switchKnob"
                // 0 at the off end of the track and 1 at the on end.
                property real position: toggle.on ? 1 : 0
                // Held down, the knob stretches away from its end of the track, as under a thumb.
                property real stretch: toggle.pressed && toggle.live && !Look.reducedMotion ? 4 : 0
                width: 12 + stretch
                height: 12
                radius: 6
                y: 3
                x: 3 + position * (track.width - 6 - width)
                color: !toggle.live ? Look.t.action_disabled_text
                       : toggle.on ? Look.t.app_surface : Look.t.control_edge
                Behavior on position {
                    enabled: !Look.reducedMotion
                    SpringAnimation {
                        spring: Look.t.springControl.spring
                        damping: Look.t.springControl.damping
                        mass: Look.t.springControl.mass
                        epsilon: Look.t.springControl.epsilon
                    }
                }
                Behavior on stretch {
                    enabled: !Look.reducedMotion
                    SpringAnimation {
                        spring: Look.t.springControl.spring
                        damping: Look.t.springControl.damping
                        mass: Look.t.springControl.mass
                        epsilon: Look.t.springControl.epsilon
                    }
                }
                Behavior on color { ColorAnimation { duration: Look.t.motionSwitch } }
            }
            FocusRing { control: toggle }
        }
        Text {
            id: label
            anchors.left: track.right
            anchors.leftMargin: 10
            anchors.verticalCenter: track.verticalCenter
            text: toggle.text
            textFormat: Text.PlainText
            color: toggle.enabled ? Look.t.text_primary : Look.t.action_disabled_text
            font.pixelSize: Look.fsBody
        }
    }
}
