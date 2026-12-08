// A slider on a shared command (`proxy`): drags and key steps commit through it.
import QtQuick
import QtQuick.Controls.Basic

Slider {
    id: fader
    property var proxy
    // The slider's units per proxy unit. A screen reader announces the slider's own value,
    // so a proxy that counts in tenths of a dB sets 0.1 here and is announced in dB.
    property real unit: 1
    from: proxy ? proxy.minimum * unit : 0
    to: proxy ? proxy.maximum * unit : unit
    value: proxy ? proxy.value * unit : 0
    // The slider units a drag lands on; 0 leaves the drag continuous.
    property real snap: 0
    stepSize: snap
    snapMode: snap > 0 ? Slider.SnapAlways : Slider.NoSnap
    enabled: proxy ? proxy.enabled : false
    implicitHeight: 24
    onMoved: proxy.setValue(value / unit)
    onPressedChanged: if (!pressed) proxy.released()
    // Assistive technology (UI Automation RangeValue) sets `value` without `moved`. Dragging commits
    // through onMoved, and a value the model already holds is only the binding following it.
    onValueChanged: if (!pressed && proxy && Math.abs(value - proxy.value * unit) > 1e-9) {
        proxy.setValue(value / unit)
        proxy.released()
    }
    Keys.onLeftPressed: nudge(-1)
    Keys.onRightPressed: nudge(1)
    Keys.onUpPressed: nudge(1)
    Keys.onDownPressed: nudge(-1)
    function nudge(direction) {
        proxy.setValue(proxy.value + direction * (proxy.step > 0 ? proxy.step : (to - from) / unit / 100))
        proxy.released()
    }
    Accessible.name: proxy ? proxy.name : ""
    Accessible.description: proxy ? proxy.toolTip : ""
    Hint { text: fader.proxy ? fader.proxy.toolTip : "" }
    background: Rectangle {
        x: fader.leftPadding
        y: fader.topPadding + fader.availableHeight / 2 - 2
        width: fader.availableWidth
        height: 4
        radius: 2
        color: !fader.enabled && Look.t.highContrast ? Look.t.action_disabled_border : Look.t.control_edge
        Rectangle {
            width: fader.visualPosition * parent.width
            height: 4
            radius: 2
            color: !fader.enabled && Look.t.highContrast ? Look.t.action_disabled_text : Look.t.accent
        }
    }
    handle: Rectangle {
        x: fader.leftPadding + fader.visualPosition * (fader.availableWidth - width)
        y: fader.topPadding + fader.availableHeight / 2 - height / 2
        width: 16
        height: 16
        radius: 8
        color: !fader.enabled && Look.t.highContrast ? Look.t.action_disabled_text : Look.t.text_primary
        scale: fader.pressed ? 1.15 : 1
        Behavior on scale { NumberAnimation { duration: Look.movement(Look.t.motionColor / 2) } }
        FocusRing { control: fader }
    }
}
