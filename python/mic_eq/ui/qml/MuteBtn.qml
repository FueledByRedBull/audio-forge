// The shared Mute button, with the scene's hover help.
import QtQuick

MuteButton {
    id: mute
    Hint { text: mute.proxy ? mute.proxy.toolTip : "" }
    raised: true
}
