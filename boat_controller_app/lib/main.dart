import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_blue_plus/flutter_blue_plus.dart';

import 'ble_protocol.dart';
import 'boat_ble_service.dart';

int headingDegreesForDisplay(double yawDegrees) {
  final normalized = (yawDegrees + 90) % 360;
  return normalized.round() % 360;
}

void main() {
  runApp(const BoogieBoardApp());
}

class BoogieBoardApp extends StatelessWidget {
  const BoogieBoardApp({super.key});

  @override
  Widget build(BuildContext context) {
    const accent = Color(0xff47e4cf);
    return MaterialApp(
      title: 'Lake Mich Skimmer',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        colorScheme: ColorScheme.fromSeed(
          seedColor: accent,
          brightness: Brightness.dark,
          surface: const Color(0xff13191f),
        ),
        scaffoldBackgroundColor: const Color(0xff080c10),
        useMaterial3: true,
        fontFamily: 'Roboto',
      ),
      home: const BoatDashboard(),
    );
  }
}

class BoatDashboard extends StatefulWidget {
  const BoatDashboard({super.key});

  @override
  State<BoatDashboard> createState() => _BoatDashboardState();
}

class _BoatDashboardState extends State<BoatDashboard> {
  static const _accent = Color(0xff47e4cf);
  static const _draftCapacityAh = 10.0;
  static const _fullThrottleAmpsPerMotor = 12.0;

  final BoatBleService _ble = BoatBleService();
  final CameraFrameAssembler _cameraAssembler = CameraFrameAssembler();
  final List<StreamSubscription<dynamic>> _subscriptions = [];

  List<ScanResult> _devices = [];
  BluetoothDevice? _device;
  BoatTelemetry? _telemetry;
  Uint8List? _cameraFrame;
  Timer? _driveTimer;
  bool _connected = false;
  bool _scanning = false;
  bool _connecting = false;
  bool _controlWritePending = false;
  BoatMode _mode = BoatMode.stopped;
  String? _errorMessage;

  @override
  void initState() {
    super.initState();
    _subscriptions
      ..add(
        _ble.telemetry.listen((value) {
          if (mounted) setState(() => _telemetry = value);
        }),
      )
      ..add(
        _ble.cameraPackets.listen((packet) {
          final frame = _cameraAssembler.addPacket(packet);
          if (frame != null && mounted) {
            setState(() => _cameraFrame = frame);
          }
        }),
      )
      ..add(
        _ble.connectionStates.listen((value) {
          if (!mounted) return;
          setState(() {
            _connected = value == BluetoothConnectionState.connected;
            if (!_connected) _mode = BoatMode.stopped;
          });
          if (!_connected) _driveTimer?.cancel();
        }),
      );
  }

  @override
  void dispose() {
    _driveTimer?.cancel();
    for (final subscription in _subscriptions) {
      unawaited(subscription.cancel());
    }
    unawaited(_ble.dispose());
    super.dispose();
  }

  Future<void> _scan() async {
    setState(() {
      _scanning = true;
      _errorMessage = null;
      _devices = [];
    });
    try {
      final results = await _ble.scanForBoats();
      if (mounted) setState(() => _devices = results);
    } on Object catch (error) {
      _showError('Bluetooth scan failed: $error');
    } finally {
      if (mounted) setState(() => _scanning = false);
    }
  }

  Future<void> _connect(BluetoothDevice device) async {
    setState(() {
      _connecting = true;
      _errorMessage = null;
    });
    try {
      await _ble.connect(device);
      if (!mounted) return;
      setState(() {
        _device = device;
        _connected = true;
        _telemetry = null;
        _cameraFrame = null;
      });
      await _setMode(BoatMode.stopped);
    } on Object catch (error) {
      _showError('Could not connect: $error');
    } finally {
      if (mounted) setState(() => _connecting = false);
    }
  }

  Future<void> _disconnect() async {
    _driveTimer?.cancel();
    if (_connected) {
      await _setMode(BoatMode.stopped);
      await _ble.disconnect();
    }
    if (mounted) {
      setState(() {
        _device = null;
        _connected = false;
        _mode = BoatMode.stopped;
      });
    }
  }

  Future<void> _setMode(BoatMode mode) async {
    if (!_connected) return;
    try {
      await _ble.sendMode(mode);
      if (mounted) setState(() => _mode = mode);
    } on Object catch (error) {
      _showError('Control command failed: $error');
    }
  }

  void _beginDrive(int port, int starboard) {
    if (!_connected) return;
    _driveTimer?.cancel();
    _mode = BoatMode.manual;
    if (mounted) setState(() {});
    _sendManual(port, starboard);
    _driveTimer = Timer.periodic(
      const Duration(milliseconds: 250),
      (_) => _sendManual(port, starboard),
    );
  }

  Future<void> _sendManual(int port, int starboard) async {
    if (_controlWritePending || !_connected) return;
    _controlWritePending = true;
    try {
      await _ble.sendManual(port, starboard);
    } on Object catch (error) {
      _showError('Manual steering failed: $error');
    } finally {
      _controlWritePending = false;
    }
  }

  Future<void> _stopDrive() async {
    _driveTimer?.cancel();
    await _setMode(BoatMode.stopped);
  }

  void _showError(String message) {
    if (!mounted) return;
    setState(() => _errorMessage = message);
  }

  double? get _estimatedHours {
    final telemetry = _telemetry;
    if (telemetry == null) return null;
    final averageCurrent =
        0.6 +
        _fullThrottleAmpsPerMotor *
            (telemetry.portThrottle + telemetry.starboardThrottle) /
            100.0;
    return _draftCapacityAh / averageCurrent;
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            final wide = constraints.maxWidth >= 820;
            final columnWidth = wide
                ? (constraints.maxWidth - 18) / 2
                : constraints.maxWidth;
            return Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 1120),
                child: ListView(
                  padding: const EdgeInsets.fromLTRB(20, 14, 20, 32),
                  children: [
                    _buildHeader(),
                    const SizedBox(height: 18),
                    _buildConnectionPanel(),
                    if (_errorMessage != null) ...[
                      const SizedBox(height: 12),
                      _ErrorBanner(message: _errorMessage!),
                    ],
                    const SizedBox(height: 16),
                    Wrap(
                      spacing: 18,
                      runSpacing: 18,
                      children: [
                        SizedBox(
                          width: columnWidth,
                          child: _buildCameraPanel(),
                        ),
                        SizedBox(
                          width: columnWidth,
                          child: _buildVesselPanel(),
                        ),
                        SizedBox(
                          width: columnWidth,
                          child: _buildThrusterPanel(),
                        ),
                        SizedBox(width: columnWidth, child: _buildDrivePanel()),
                      ],
                    ),
                    const SizedBox(height: 18),
                    _buildBatteryPanel(),
                    const SizedBox(height: 14),
                    const Text(
                      'Manual controls are hold-to-run. Release any direction to stop.',
                      textAlign: TextAlign.center,
                      style: TextStyle(color: Color(0xff89959e), fontSize: 12),
                    ),
                  ],
                ),
              ),
            );
          },
        ),
      ),
    );
  }

  Widget _buildHeader() {
    return Row(
      children: [
        Container(
          width: 42,
          height: 42,
          decoration: BoxDecoration(
            color: _accent.withValues(alpha: 0.12),
            borderRadius: BorderRadius.circular(14),
          ),
          child: const Icon(Icons.sailing, color: _accent, size: 23),
        ),
        const SizedBox(width: 12),
        const Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'LAKE MICHIGAN',
                style: TextStyle(
                  color: Color(0xff8e9ba4),
                  fontSize: 10,
                  fontWeight: FontWeight.w700,
                  letterSpacing: 2,
                ),
              ),
              SizedBox(height: 2),
              Text(
                'Skimmer control',
                style: TextStyle(fontSize: 20, fontWeight: FontWeight.w600),
              ),
            ],
          ),
        ),
        _ConnectionBadge(connected: _connected),
      ],
    );
  }

  Widget _buildConnectionPanel() {
    final selected = _device;
    return _Panel(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Expanded(
                child: Text(
                  'BOAT CONNECTION',
                  style: TextStyle(
                    color: Color(0xffaeb9c1),
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 1.4,
                  ),
                ),
              ),
              if (_connected && selected != null)
                TextButton.icon(
                  onPressed: _disconnect,
                  icon: const Icon(Icons.link_off, size: 16),
                  label: const Text('Disconnect'),
                )
              else
                FilledButton.tonalIcon(
                  onPressed: _scanning || _connecting ? null : _scan,
                  icon: _scanning
                      ? const SizedBox(
                          width: 15,
                          height: 15,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.bluetooth_searching, size: 18),
                  label: Text(_scanning ? 'Scanning' : 'Find boat'),
                ),
            ],
          ),
          const SizedBox(height: 6),
          if (_connected && selected != null)
            Text(
              selected.platformName.isEmpty
                  ? selected.remoteId.str
                  : selected.platformName,
              style: const TextStyle(color: Color(0xffe6edf1), fontSize: 14),
            )
          else if (_connecting)
            const LinearProgressIndicator(minHeight: 2)
          else if (_devices.isEmpty)
            const Text(
              'No LakeMichSkimmer found. Turn on Bluetooth, keep the ESP32 '
              'nearby, and confirm its Serial Monitor shows '
              '"# OK BLE: LakeMichSkimmer binary service ready".',
              style: TextStyle(color: Color(0xff89959e), fontSize: 12),
            )
          else
            ..._devices.map(_buildDeviceTile),
        ],
      ),
    );
  }

  Widget _buildDeviceTile(ScanResult result) {
    final name = result.advertisementData.advName.isNotEmpty
        ? result.advertisementData.advName
        : result.device.platformName;
    return ListTile(
      contentPadding: EdgeInsets.zero,
      leading: const Icon(Icons.sailing, color: _accent),
      title: Text(name.isEmpty ? result.device.remoteId.str : name),
      subtitle: Text('Signal ${result.rssi} dBm'),
      trailing: TextButton(
        onPressed: _connecting ? null : () => _connect(result.device),
        child: const Text('Connect'),
      ),
    );
  }

  Widget _buildCameraPanel() {
    final cameraReady = _telemetry?.cameraReady ?? false;
    return _Panel(
      padding: EdgeInsets.zero,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const _PanelHeading(
            icon: Icons.videocam_outlined,
            title: 'LIVE CAMERA',
            trailing: 'BLE · QQVGA',
          ),
          ClipRRect(
            borderRadius: const BorderRadius.vertical(
              bottom: Radius.circular(18),
            ),
            child: AspectRatio(
              aspectRatio: 4 / 3,
              child: _cameraFrame == null
                  ? ColoredBox(
                      color: const Color(0xff090d11),
                      child: Center(
                        child: Column(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              Icons.photo_camera_outlined,
                              size: 34,
                              color: cameraReady
                                  ? const Color(0xff65727c)
                                  : const Color(0xff3f4951),
                            ),
                            const SizedBox(height: 9),
                            Text(
                              cameraReady
                                  ? 'Waiting for first frame'
                                  : 'Camera unavailable',
                              style: const TextStyle(
                                color: Color(0xff89959e),
                                fontSize: 12,
                              ),
                            ),
                          ],
                        ),
                      ),
                    )
                  : Image.memory(
                      _cameraFrame!,
                      fit: BoxFit.cover,
                      gaplessPlayback: true,
                      errorBuilder: (context, error, stackTrace) =>
                          const Center(
                            child: Text('Camera frame could not be decoded'),
                          ),
                    ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildVesselPanel() {
    final telemetry = _telemetry;
    return _Panel(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const _PanelHeading(
            icon: Icons.view_in_ar_outlined,
            title: 'VESSEL',
            trailing: '3D VIEW',
          ),
          const SizedBox(height: 12),
          Container(
            height: 150,
            width: double.infinity,
            decoration: BoxDecoration(
              color: const Color(0xff0c1116),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: const Color(0xff26313a)),
            ),
            child: const Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(Icons.view_in_ar, size: 32, color: Color(0xff58656e)),
                  SizedBox(height: 8),
                  Text(
                    '3D rendering placeholder',
                    style: TextStyle(color: Color(0xff89959e), fontSize: 12),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: _SmallMetric(
                  label: 'HEADING',
                  value: telemetry?.imuValid == true
                      ? '${headingDegreesForDisplay(telemetry!.yawDegrees)}°'
                      : '—',
                ),
              ),
              Expanded(
                child: _SmallMetric(
                  label: 'WAVE',
                  value: telemetry == null ? '—' : '${telemetry.waveStrength}%',
                  accent: telemetry?.waveIncoming ?? false,
                ),
              ),
              Expanded(
                child: _SmallMetric(
                  label: 'STATE',
                  value: _stateName(telemetry?.state),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildThrusterPanel() {
    final telemetry = _telemetry;
    return _Panel(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const _PanelHeading(
            icon: Icons.speed,
            title: 'THRUSTER OUTPUT',
            trailing: 'LIVE',
          ),
          const SizedBox(height: 20),
          _ThrusterMeter(label: 'PORT', percent: telemetry?.portThrottle ?? 0),
          const SizedBox(height: 22),
          _ThrusterMeter(
            label: 'STARBOARD',
            percent: telemetry?.starboardThrottle ?? 0,
          ),
          const SizedBox(height: 16),
          const Text(
            'ESC output is capped at 1500 μs in firmware.',
            style: TextStyle(color: Color(0xff89959e), fontSize: 11),
          ),
        ],
      ),
    );
  }

  Widget _buildDrivePanel() {
    return _Panel(
      child: Column(
        children: [
          Row(
            children: [
              const Expanded(
                child: _PanelHeading(
                  icon: Icons.gamepad_outlined,
                  title: 'DRIVE',
                ),
              ),
              TextButton(
                onPressed: !_connected
                    ? null
                    : () => _setMode(
                        _mode == BoatMode.autonomous
                            ? BoatMode.stopped
                            : BoatMode.autonomous,
                      ),
                child: Text(
                  _mode == BoatMode.autonomous ? 'DISARM' : 'ENABLE AUTO',
                  style: const TextStyle(fontSize: 11, letterSpacing: 0.5),
                ),
              ),
            ],
          ),
          const SizedBox(height: 4),
          Text(
            _mode == BoatMode.autonomous
                ? 'Autonomous guidance enabled'
                : _mode == BoatMode.manual
                ? 'Manual steering · release to stop'
                : 'Manual control is disarmed',
            style: const TextStyle(color: Color(0xff89959e), fontSize: 12),
          ),
          const SizedBox(height: 18),
          _DirectionButton(
            label: 'FORWARD',
            icon: Icons.keyboard_arrow_up,
            enabled: _connected,
            onPressed: () => _beginDrive(55, 55),
            onReleased: _stopDrive,
          ),
          const SizedBox(height: 10),
          Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              _DirectionButton(
                label: 'LEFT',
                icon: Icons.keyboard_arrow_left,
                enabled: _connected,
                onPressed: () => _beginDrive(30, 55),
                onReleased: _stopDrive,
              ),
              const SizedBox(width: 10),
              SizedBox(
                width: 82,
                height: 82,
                child: OutlinedButton(
                  onPressed: _connected ? _stopDrive : null,
                  style: OutlinedButton.styleFrom(
                    foregroundColor: const Color(0xffff8279),
                    side: const BorderSide(color: Color(0xff513b3a)),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(20),
                    ),
                  ),
                  child: const Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(Icons.stop_circle_outlined, size: 24),
                      SizedBox(height: 3),
                      Text(
                        'STOP',
                        style: TextStyle(fontSize: 10, letterSpacing: 1),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(width: 10),
              _DirectionButton(
                label: 'RIGHT',
                icon: Icons.keyboard_arrow_right,
                enabled: _connected,
                onPressed: () => _beginDrive(55, 30),
                onReleased: _stopDrive,
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildBatteryPanel() {
    final telemetry = _telemetry;
    final hours = _estimatedHours;
    final measuredPercent = telemetry?.batteryPercent;
    final remaining = measuredPercent == null
        ? (hours == null ? '—' : '~${hours.toStringAsFixed(1)} h')
        : '$measuredPercent%';

    return _Panel(
      child: Row(
        children: [
          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              color: _accent.withValues(alpha: 0.10),
              borderRadius: BorderRadius.circular(13),
            ),
            child: const Icon(Icons.battery_charging_full, color: _accent),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'BATTERY · DRAFT ESTIMATE',
                  style: TextStyle(
                    color: Color(0xffaeb9c1),
                    fontSize: 10,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 1.1,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  remaining,
                  style: const TextStyle(
                    fontSize: 19,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  measuredPercent == null
                      ? 'Model: ${_draftCapacityAh.toStringAsFixed(0)} Ah pack, '
                            '${_fullThrottleAmpsPerMotor.toStringAsFixed(0)} A/motor at full throttle'
                      : 'Battery percentage reported by the boat',
                  style: const TextStyle(
                    color: Color(0xff89959e),
                    fontSize: 10,
                  ),
                ),
              ],
            ),
          ),
          if (measuredPercent != null)
            Text(
              '$measuredPercent%',
              style: const TextStyle(
                color: _accent,
                fontSize: 18,
                fontWeight: FontWeight.w600,
              ),
            ),
        ],
      ),
    );
  }

  String _stateName(int? state) {
    switch (state) {
      case 0:
        return 'ARM';
      case 1:
        return 'MANUAL';
      case 2:
        return 'TRACK';
      case 3:
        return 'SURF';
      case 4:
        return 'OUT';
      case 5:
        return 'RETURN';
      case 6:
        return 'IDLE';
      case 7:
        return 'SAFE';
      case 8:
        return 'STOP';
      default:
        return '—';
    }
  }
}

class _Panel extends StatelessWidget {
  const _Panel({required this.child, this.padding = const EdgeInsets.all(16)});

  final Widget child;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: const Color(0xff13191f),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xff222b32)),
      ),
      child: child,
    );
  }
}

class _PanelHeading extends StatelessWidget {
  const _PanelHeading({required this.icon, required this.title, this.trailing});

  final IconData icon;
  final String title;
  final String? trailing;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Icon(icon, size: 17, color: const Color(0xffaeb9c1)),
        const SizedBox(width: 8),
        Text(
          title,
          style: const TextStyle(
            color: Color(0xffd9e0e5),
            fontSize: 11,
            fontWeight: FontWeight.w700,
            letterSpacing: 1.1,
          ),
        ),
        const Spacer(),
        if (trailing != null)
          Text(
            trailing!,
            style: const TextStyle(
              color: Color(0xff829099),
              fontSize: 9,
              letterSpacing: 1,
            ),
          ),
      ],
    );
  }
}

class _ConnectionBadge extends StatelessWidget {
  const _ConnectionBadge({required this.connected});

  final bool connected;

  @override
  Widget build(BuildContext context) {
    final color = connected ? const Color(0xff47e4cf) : const Color(0xff89959e);
    return Row(
      children: [
        Icon(
          connected ? Icons.bluetooth_connected : Icons.bluetooth_disabled,
          color: color,
          size: 16,
        ),
        const SizedBox(width: 6),
        Text(
          connected ? 'CONNECTED' : 'OFFLINE',
          style: TextStyle(
            color: color,
            fontSize: 10,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.8,
          ),
        ),
      ],
    );
  }
}

class _ThrusterMeter extends StatelessWidget {
  const _ThrusterMeter({required this.label, required this.percent});

  final String label;
  final int percent;

  @override
  Widget build(BuildContext context) {
    final normalized = (percent / 100).clamp(0.0, 1.0);
    final pulse = 1000 + (percent * 5);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            Expanded(
              child: Text(
                label,
                style: const TextStyle(
                  color: Color(0xffaeb9c1),
                  fontSize: 10,
                  fontWeight: FontWeight.w700,
                  letterSpacing: 1.1,
                ),
              ),
            ),
            Text(
              '$percent%',
              style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
            ),
          ],
        ),
        const SizedBox(height: 8),
        ClipRRect(
          borderRadius: BorderRadius.circular(5),
          child: LinearProgressIndicator(
            value: normalized,
            minHeight: 7,
            backgroundColor: const Color(0xff26313a),
            color: _BoatDashboardState._accent,
          ),
        ),
        const SizedBox(height: 6),
        Text(
          '$pulse μs · safe output scale',
          style: const TextStyle(color: Color(0xff89959e), fontSize: 10),
        ),
      ],
    );
  }
}

class _SmallMetric extends StatelessWidget {
  const _SmallMetric({
    required this.label,
    required this.value,
    this.accent = false,
  });

  final String label;
  final String value;
  final bool accent;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label,
          style: const TextStyle(
            color: Color(0xff89959e),
            fontSize: 9,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.8,
          ),
        ),
        const SizedBox(height: 4),
        Text(
          value,
          style: TextStyle(
            color: accent ? _BoatDashboardState._accent : Colors.white,
            fontSize: 12,
            fontWeight: FontWeight.w600,
          ),
        ),
      ],
    );
  }
}

class _DirectionButton extends StatelessWidget {
  const _DirectionButton({
    required this.label,
    required this.icon,
    required this.enabled,
    required this.onPressed,
    required this.onReleased,
  });

  final String label;
  final IconData icon;
  final bool enabled;
  final VoidCallback onPressed;
  final Future<void> Function() onReleased;

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTapDown: enabled ? (_) => onPressed() : null,
      onTapUp: enabled ? (_) => unawaited(onReleased()) : null,
      onTapCancel: enabled ? () => unawaited(onReleased()) : null,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 100),
        width: 82,
        height: 82,
        decoration: BoxDecoration(
          color: enabled ? const Color(0xff1a252c) : const Color(0xff151a1f),
          borderRadius: BorderRadius.circular(20),
          border: Border.all(
            color: enabled ? const Color(0xff34434b) : const Color(0xff242b31),
          ),
        ),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(
              icon,
              size: 31,
              color: enabled
                  ? _BoatDashboardState._accent
                  : const Color(0xff58636a),
            ),
            const SizedBox(height: 3),
            Text(
              label,
              style: const TextStyle(
                color: Color(0xffd2dbe0),
                fontSize: 9,
                fontWeight: FontWeight.w700,
                letterSpacing: 0.8,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ErrorBanner extends StatelessWidget {
  const _ErrorBanner({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xff3a211f),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        children: [
          const Icon(Icons.error_outline, color: Color(0xffff8279), size: 18),
          const SizedBox(width: 9),
          Expanded(
            child: Text(
              message,
              style: const TextStyle(color: Color(0xffffb0a9), fontSize: 12),
            ),
          ),
        ],
      ),
    );
  }
}
