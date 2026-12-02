// A fade from clear to opaque, as long as the theme's colour change.
import QtQuick

NumberAnimation {
    from: 0
    to: 1
    duration: Look.t.motionColor
    easing.type: Easing.OutCubic
}
