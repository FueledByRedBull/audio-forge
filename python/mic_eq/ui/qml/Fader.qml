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
    // The slider units a drag or track click lands on; 0 leaves the drag continuous.
    // Keep stepSize exposed at rest for assistive technology (RangeValue SmallChange/LargeChange),
    // and suspend it during pointer interaction so stationary thumb clicks never round a typed value.
    property real snap: 0
    // De-emphasize fill/thumb when the paired feature (e.g. headphone monitor) is turned off.
    property bool muted: false
    // Bipolar sliders (e.g. EQ Gain -12..+12 dB) anchor active fill at zero rather than the left edge.
    property bool bipolar: false
    readonly property real zeroPos: to > from ? Math.max(0, Math.min(1, (0 - from) / (to - from))) : 0.5
    stepSize: pressed ? 0 : snap
    snapMode: Slider.NoSnap
    enabled: proxy ? proxy.enabled : false
    implicitHeight: 24
    property real _pressPos: 0
    property real _pressX: 0
    property real _lastX: 0
    property bool _startedOnThumb: false
    property bool _armed: false
    readonly property real _snappedPos: to > from
                                        ? Math.max(0, Math.min(1, (snapped(value) - from) / (to - from))) : 0
    readonly property real _shownPosition: pressed && snap > 0 && to > from
                                           ? (_armed ? (mirrored ? 1 - _snappedPos : _snappedPos) : _pressPos)
                                           : visualPosition
    function snapped(raw: real): real {
        if (snap <= 0)
            return raw
        const rounded = Math.round(raw / snap) * snap
        return Math.max(from, Math.min(to, rounded))
    }
    // Observe the raw press and travel coordinates without stealing the grab from Slider.
    // Keep _lastX latched through release because touch deactivates PointHandler before moved fires.
    PointHandler {
        id: pointer
        acceptedButtons: Qt.LeftButton
        onActiveChanged: if (active) {
            const current = fader.proxy ? fader.proxy.value * fader.unit : fader.value
            const pos = fader.to > fader.from
                        ? Math.max(0, Math.min(1, (current - fader.from) / (fader.to - fader.from))) : 0
            const visPos = fader.mirrored ? 1 - pos : pos
            const handleWidth = fader.handle ? fader.handle.width : 16
            const handleCenter = fader.leftPadding + visPos * (fader.availableWidth - handleWidth) + handleWidth / 2
            fader._pressPos = visPos
            fader._pressX = point.pressPosition.x
            fader._lastX = point.position.x
            fader._startedOnThumb = Math.abs(point.pressPosition.x - handleCenter) <= handleWidth / 2
        }
        onPointChanged: if (active) fader._lastX = point.position.x
    }
    onMoved: {
        if (!proxy)
            return
        if (!_armed && _startedOnThumb && Math.abs(_lastX - _pressX) <= 3) {
            // Stationary click/tap or <= 3 px jitter anywhere on the thumb: preserve the existing value.
            return
        }
        _armed = true
        proxy.setValue(snapped(value) / unit)
    }
    onPressedChanged: {
        if (pressed) {
            const current = proxy ? proxy.value * unit : value
            const pos = to > from ? Math.max(0, Math.min(1, (current - from) / (to - from))) : 0
            _pressPos = mirrored ? 1 - pos : pos
            _armed = false
        } else {
            const wasArmed = _armed
            _armed = false
            _startedOnThumb = false
            // Re-attach the declarative binding so the handle reflects the model's exact value.
            value = Qt.binding(() => fader.proxy ? fader.proxy.value * fader.unit : 0)
            if (wasArmed && proxy)
                proxy.released()
        }
    }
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
        y: fader.topPadding + fader.availableHeight / 2 - 2.5
        width: fader.availableWidth
        height: 5
        radius: 2.5
        color: !fader.enabled && Look.t.highContrast ? Look.t.action_disabled_border : Look.t.control_edge
        Rectangle {
            visible: !Look.t.highContrast
            anchors.fill: parent
            radius: parent.radius
            color: Look.t.meter_segment_off
            border.width: 1
            border.color: Look.t.panel_edge
        }
        Rectangle {
            visible: !Look.t.highContrast
            x: 1
            y: 0
            width: Math.max(0, parent.width - 2)
            height: 1
            color: Qt.alpha(Look.t.window_ground, 0.35)
        }
        // Center zero notch for bipolar controls (e.g. EQ Gain): dark casing + crisp hairline tick.
        Rectangle {
            visible: fader.bipolar
            z: 2
            x: Math.round(fader.zeroPos * parent.width) - 2
            y: -5
            width: 4
            height: 15
            radius: 1.5
            color: Look.t.highContrast ? "transparent" : Qt.alpha(Look.t.window_ground, 0.72)
            Accessible.ignored: true
            Rectangle {
                anchors.centerIn: parent
                width: 2
                height: 13
                radius: 1
                color: Look.t.highContrast ? Look.t.hover_text : Look.t.text_muted
                Accessible.ignored: true
            }
        }
        Rectangle {
            z: 1
            readonly property real anchorPos: fader.bipolar
                ? (fader.mirrored ? 1 - fader.zeroPos : fader.zeroPos)
                : (fader.mirrored ? 1 : 0)
            x: Math.min(anchorPos, fader._shownPosition) * parent.width
            width: Math.abs(fader._shownPosition - anchorPos) * parent.width
            height: 5
            radius: 2.5
            color: !fader.enabled && Look.t.highContrast ? Look.t.action_disabled_text
                 : !fader.enabled && !Look.t.highContrast ? Look.t.border_strong
                 : (fader.muted && !Look.t.highContrast ? Look.t.text_dim : Look.t.accent)
        }
    }
    handle: Rectangle {
        x: fader.leftPadding + fader._shownPosition * (fader.availableWidth - width)
        y: fader.topPadding + fader.availableHeight / 2 - height / 2
        width: 16
        height: 16
        radius: 8
        color: !fader.enabled && Look.t.highContrast ? Look.t.action_disabled_text
             : !fader.enabled && !Look.t.highContrast ? Look.t.text_dim
             : (fader.muted && !Look.t.highContrast ? Look.t.text_muted : Look.t.text_primary)
        border.width: !Look.t.highContrast && fader.enabled ? 1 : 0
        border.color: Qt.alpha(Look.t.window_ground, 0.45)
        scale: fader.pressed && !Look.reducedMotion ? 1.15 : 1
        Behavior on scale {
            enabled: !Look.reducedMotion
            SpringAnimation {
                spring: Look.t.springPress.spring
                damping: Look.t.springPress.damping
                mass: Look.t.springPress.mass
                epsilon: Look.t.springPress.epsilon
            }
        }
        Rectangle {
            z: -1
            anchors.fill: parent
            anchors.margins: -5
            radius: width / 2
            visible: !Look.t.highContrast && fader.enabled && !fader.muted
            color: Qt.alpha(Look.t.accent, fader.pressed ? 0.28 : fader.hovered ? 0.16 : 0)
            Behavior on color { ColorAnimation { duration: Look.t.motionRow } }
        }
        FocusRing { control: fader }
    }
}
