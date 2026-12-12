import 'dart:typed_data';

const String boatServiceUuid = '0000ffe0-0000-1000-8000-00805f9b34fb';
const String telemetryCharacteristicUuid =
    '0000ffe1-0000-1000-8000-00805f9b34fb';
const String cameraCharacteristicUuid = '0000ffe2-0000-1000-8000-00805f9b34fb';
const String controlCharacteristicUuid = '0000ffe3-0000-1000-8000-00805f9b34fb';

const int _magic = 0xb7;
const int _version = 1;
const int _headerLength = 5;

enum BoatMode {
  stopped(0),
  manual(1),
  autonomous(2);

  const BoatMode(this.value);
  final int value;
}

class BoatTelemetry {
  const BoatTelemetry({
    required this.state,
    required this.flags,
    required this.yawDegrees,
    required this.pitchDegrees,
    required this.rollDegrees,
    required this.targetX,
    required this.targetProximity,
    required this.confidence,
    required this.portThrottle,
    required this.starboardThrottle,
    required this.waveStrength,
    required this.batteryPercent,
  });

  final int state;
  final int flags;
  final double yawDegrees;
  final int pitchDegrees;
  final int rollDegrees;
  final double targetX;
  final double targetProximity;
  final int confidence;
  final int portThrottle;
  final int starboardThrottle;
  final int waveStrength;
  final int? batteryPercent;

  bool get targetVisible => (flags & 1) != 0;
  bool get imuValid => (flags & 2) != 0;
  bool get waveIncoming => (flags & 4) != 0;
  bool get cameraReady => (flags & 8) != 0;

  static BoatTelemetry? tryParse(List<int> packet) {
    if (packet.length != _headerLength + 13 ||
        packet[0] != _magic ||
        packet[1] != _version ||
        packet[2] != 1 ||
        packet[4] != 13) {
      return null;
    }

    final data = ByteData.sublistView(Uint8List.fromList(packet));
    final offset = _headerLength;
    final battery = data.getUint8(offset + 12);
    return BoatTelemetry(
      state: data.getUint8(offset),
      flags: data.getUint8(offset + 1),
      yawDegrees: data.getInt16(offset + 2, Endian.little) / 10.0,
      pitchDegrees: data.getInt8(offset + 4),
      rollDegrees: data.getInt8(offset + 5),
      targetX: data.getInt8(offset + 6) / 100.0,
      targetProximity: data.getUint8(offset + 7) / 100.0,
      confidence: data.getUint8(offset + 8),
      portThrottle: data.getUint8(offset + 9),
      starboardThrottle: data.getUint8(offset + 10),
      waveStrength: data.getUint8(offset + 11),
      batteryPercent: battery == 0xff ? null : battery,
    );
  }
}

Uint8List encodeControlPacket({
  required BoatMode mode,
  required int sequence,
  int portThrottle = 0,
  int starboardThrottle = 0,
  int leaseMilliseconds = 0,
}) {
  final packet = Uint8List(_headerLength + 5);
  packet[0] = _magic;
  packet[1] = _version;
  packet[2] = 2;
  packet[3] = sequence & 0xff;
  packet[4] = 5;
  packet[5] = mode.value;
  packet[6] = portThrottle.clamp(0, 100).toInt();
  packet[7] = starboardThrottle.clamp(0, 100).toInt();
  ByteData.sublistView(packet)
      .setUint16(8, leaseMilliseconds.clamp(0, 1000).toInt(), Endian.little);
  return packet;
}

class CameraFrameAssembler {
  int? _frameId;
  int? _expectedChunks;
  List<Uint8List?> _chunks = const [];

  Uint8List? addPacket(List<int> packet) {
    if (packet.length < _headerLength + 4 ||
        packet[0] != _magic ||
        packet[1] != _version ||
        packet[2] != 3 ||
        packet.length != _headerLength + packet[4] ||
        packet[4] < 4) {
      return null;
    }

    final frameId = packet[5] | (packet[6] << 8);
    final chunkIndex = packet[7];
    final chunkCount = packet[8];
    if (chunkCount == 0 || chunkIndex >= chunkCount) return null;

    if (_frameId != frameId || _expectedChunks != chunkCount) {
      _frameId = frameId;
      _expectedChunks = chunkCount;
      _chunks = List<Uint8List?>.filled(chunkCount, null);
    }

    _chunks[chunkIndex] = Uint8List.fromList(packet.sublist(9));
    if (_chunks.any((chunk) => chunk == null)) return null;

    final frameLength = _chunks.fold<int>(
      0,
      (length, chunk) => length + chunk!.length,
    );
    final frame = Uint8List(frameLength);
    var offset = 0;
    for (final chunk in _chunks) {
      final bytes = chunk!;
      frame.setRange(offset, offset + bytes.length, bytes);
      offset += bytes.length;
    }
    _frameId = null;
    _expectedChunks = null;
    _chunks = const [];
    return frame;
  }
}
