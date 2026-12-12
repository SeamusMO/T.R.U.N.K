import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_blue_plus/flutter_blue_plus.dart';
import 'package:permission_handler/permission_handler.dart';

import 'ble_protocol.dart';

class BoatBleService {
  final StreamController<BoatTelemetry> _telemetry =
      StreamController<BoatTelemetry>.broadcast();
  final StreamController<List<int>> _cameraPackets =
      StreamController<List<int>>.broadcast();
  final StreamController<BluetoothConnectionState> _connectionStates =
      StreamController<BluetoothConnectionState>.broadcast();

  Stream<BoatTelemetry> get telemetry => _telemetry.stream;
  Stream<List<int>> get cameraPackets => _cameraPackets.stream;
  Stream<BluetoothConnectionState> get connectionStates =>
      _connectionStates.stream;

  BluetoothDevice? _device;
  BluetoothCharacteristic? _control;
  StreamSubscription<List<int>>? _telemetrySubscription;
  StreamSubscription<List<int>>? _cameraSubscription;
  StreamSubscription<BluetoothConnectionState>? _connectionSubscription;
  int _controlSequence = 0;

  Future<List<ScanResult>> scanForBoats({
    Duration timeout = const Duration(seconds: 20),
  }) async {
    await _requestBluetoothPermissions();
    final adapterState = await FlutterBluePlus.adapterState.first;
    if (adapterState != BluetoothAdapterState.on) {
      throw StateError(
        'Bluetooth is ${adapterState.name}. Turn Bluetooth on and try again.',
      );
    }

    final results = <ScanResult>[];
    final subscription = FlutterBluePlus.scanResults.listen((scanResults) {
      results
        ..clear()
        ..addAll(scanResults.where(_isBoatAdvertisement));
    });

    try {
      await FlutterBluePlus.startScan(
        // Android can omit advertised service UUIDs from scan results on some
        // phones; scan broadly there and identify the boat locally by UUID/name.
        withServices: Platform.isAndroid ? const [] : [Guid(boatServiceUuid)],
        timeout: timeout,
      );
      await Future<void>.delayed(timeout);
    } finally {
      await subscription.cancel();
      await FlutterBluePlus.stopScan();
    }
    return results;
  }

  bool _isBoatAdvertisement(ScanResult result) {
    final hasBoatService = result.advertisementData.serviceUuids.any(
      (uuid) => uuid.str128.toLowerCase() == boatServiceUuid,
    );
    final names = [
      result.advertisementData.advName,
      result.device.platformName,
    ];
    final hasBoatName = names.any(
      (name) => name.toLowerCase().startsWith('lakemichskimmer'),
    );
    return hasBoatService || hasBoatName;
  }

  Future<void> connect(BluetoothDevice device) async {
    await _requestBluetoothPermissions();
    await disconnect();
    _device = device;
    await device.connect(
      autoConnect: false,
      timeout: const Duration(seconds: 15),
      license: License.nonprofit,
    );
    _connectionSubscription = device.connectionState.listen(
      _connectionStates.add,
    );

    try {
      if (Platform.isAndroid) await device.requestMtu(185);
      final services = await device.discoverServices();
      BluetoothService? boatService;
      for (final service in services) {
        if (service.uuid == Guid(boatServiceUuid)) {
          boatService = service;
          break;
        }
      }
      if (boatService == null) {
        throw StateError(
          'The selected device does not expose the boat service.',
        );
      }

      final telemetry = _findCharacteristic(
        boatService,
        telemetryCharacteristicUuid,
      );
      final camera = _findCharacteristic(boatService, cameraCharacteristicUuid);
      _control = _findCharacteristic(boatService, controlCharacteristicUuid);

      _telemetrySubscription = telemetry.lastValueStream.listen((packet) {
        final parsed = BoatTelemetry.tryParse(packet);
        if (parsed != null) {
          _telemetry.add(parsed);
        } else {
          debugPrint('Ignored malformed boat telemetry packet.');
        }
      });
      _cameraSubscription = camera.lastValueStream.listen(_cameraPackets.add);
      await telemetry.setNotifyValue(true);
      await camera.setNotifyValue(true);
    } catch (_) {
      await device.disconnect();
      rethrow;
    }
  }

  Future<void> sendMode(BoatMode mode) {
    return _writeControl(
      mode: mode,
      portThrottle: 0,
      starboardThrottle: 0,
      leaseMilliseconds: 0,
    );
  }

  Future<void> sendManual(int port, int starboard) {
    return _writeControl(
      mode: BoatMode.manual,
      portThrottle: port,
      starboardThrottle: starboard,
      leaseMilliseconds: 700,
    );
  }

  Future<void> _writeControl({
    required BoatMode mode,
    required int portThrottle,
    required int starboardThrottle,
    required int leaseMilliseconds,
  }) async {
    final characteristic = _control;
    if (characteristic == null) {
      throw StateError('Connect to the boat before sending controls.');
    }
    final packet = encodeControlPacket(
      mode: mode,
      sequence: _controlSequence++,
      portThrottle: portThrottle,
      starboardThrottle: starboardThrottle,
      leaseMilliseconds: leaseMilliseconds,
    );
    await characteristic.write(packet);
  }

  Future<void> disconnect() async {
    await _telemetrySubscription?.cancel();
    await _cameraSubscription?.cancel();
    await _connectionSubscription?.cancel();
    _telemetrySubscription = null;
    _cameraSubscription = null;
    _connectionSubscription = null;
    _control = null;

    final device = _device;
    _device = null;
    if (device != null) await device.disconnect();
  }

  Future<void> dispose() async {
    await disconnect();
    await _telemetry.close();
    await _cameraPackets.close();
    await _connectionStates.close();
  }

  BluetoothCharacteristic _findCharacteristic(
    BluetoothService service,
    String uuid,
  ) {
    for (final characteristic in service.characteristics) {
      if (characteristic.uuid == Guid(uuid)) return characteristic;
    }
    throw StateError('The boat service is missing characteristic $uuid.');
  }

  Future<void> _requestBluetoothPermissions() async {
    if (!Platform.isAndroid) return;

    final scan = await Permission.bluetoothScan.request();
    final connect = await Permission.bluetoothConnect.request();
    if (!scan.isGranted || !connect.isGranted) {
      throw StateError('Bluetooth scan and connect permissions are required.');
    }
  }
}
