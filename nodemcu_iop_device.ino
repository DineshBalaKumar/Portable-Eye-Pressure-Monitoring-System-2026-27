/*
  NodeMCU (ESP8266) — Portable IOP Screening Device firmware
  ------------------------------------------------------------
  - Drives an air-puff pressure pump (PWM, pin D5, through a MOSFET/
    driver — never wire a pump directly to a GPIO) through a smooth
    10-second dynamic pressure pulse.
  - Simultaneously samples a VL53L0X time-of-flight sensor every
    100 ms to track target (corneal) displacement during the pulse.
  - Runs continuous 10-second acquisition cycles in the background and
    caches the most recent one.
  - Serves a tiny HTTP API so a client (the Python digital-twin app)
    can read the latest cycle at any time:
        GET /status  -> JSON of the most recently completed cycle
        GET /start   -> forces a fresh cycle to begin immediately,
                         then returns once it completes
        GET /        -> plain-text status page

  Wiring:
    VL53L0X  SDA -> D2 (GPIO4)
    VL53L0X  SCL -> D1 (GPIO5)
    VL53L0X  VIN -> 3V3, GND -> GND
    Pump driver PWM in -> D5 (GPIO14)  (through a MOSFET/relay driver)

  Libraries needed (Arduino Library Manager):
    - VL53L0X by Pololu
    - ArduinoJson (v6.x)

  NOTE: This firmware and the accompanying ML pipeline are a student /
  prototype project. Nothing here is a validated medical device or a
  clinical diagnostic tool.
*/

#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <Wire.h>
#include <VL53L0X.h>
#include <ArduinoJson.h>

// ---------------- User config ----------------
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

const uint8_t PUMP_PIN = D5;      // GPIO14, PWM to pump driver

const uint16_t CYCLE_MS       = 10000;              // 10 s acquisition window
const uint16_t SAMPLE_MS      = 100;                 // one sample every 100 ms
const uint16_t N_SAMPLES      = CYCLE_MS / SAMPLE_MS; // -> 100 samples/cycle
const uint16_t PUMP_PWM_MAX   = 900;                  // 0-1023, peak drive strength
const float    PULSE_CENTER_S = 5.0f;                 // Gaussian pulse center (s)
const float    PULSE_WIDTH_S  = 1.4f;                 // Gaussian pulse width (s)

// Set false if you only want a cycle to run when /start is hit,
// instead of continuously looping in the background.
bool g_runContinuous = true;

// ---------------- Globals ----------------
VL53L0X sensor;
ESP8266WebServer server(80);

float    g_time_s[N_SAMPLES];
float    g_distance_mm[N_SAMPLES];
uint16_t g_pump_pwm[N_SAMPLES];

bool     g_dataReady  = false;
uint32_t g_cycleCount = 0;

// ---------------- Helpers ----------------
uint16_t pumpProfile(float t_s) {
  float x = (t_s - PULSE_CENTER_S) / PULSE_WIDTH_S;
  float v = PUMP_PWM_MAX * expf(-(x * x));
  if (v < 0) v = 0;
  if (v > 1023) v = 1023;
  return (uint16_t)v;
}

void runAcquisitionCycle() {
  for (uint16_t i = 0; i < N_SAMPLES; i++) {
    float t_s = i * (SAMPLE_MS / 1000.0f);
    uint16_t pwm = pumpProfile(t_s);

    analogWrite(PUMP_PIN, pwm);
    uint16_t dist = sensor.readRangeSingleMillimeters();
    if (sensor.timeoutOccurred()) {
      dist = 0;  // mark a bad sample; the client filters/ignores zeros
    }

    g_time_s[i]     = t_s;
    g_distance_mm[i] = dist;
    g_pump_pwm[i]    = pwm;

    // Service any pending HTTP requests while we sample, so /status
    // stays responsive even mid-cycle.
    server.handleClient();
    delay(SAMPLE_MS);
  }
  analogWrite(PUMP_PIN, 0);  // pump off between cycles
  g_dataReady = true;
  g_cycleCount++;
}

void handleStatus() {
  DynamicJsonDocument doc(8192);
  doc["ready"]       = g_dataReady;
  doc["cycle_count"] = g_cycleCount;
  doc["n_samples"]   = N_SAMPLES;
  doc["sample_ms"]   = SAMPLE_MS;

  JsonArray t = doc.createNestedArray("t_s");
  JsonArray d = doc.createNestedArray("distance_mm");
  JsonArray p = doc.createNestedArray("pump_pwm");
  for (uint16_t i = 0; i < N_SAMPLES; i++) {
    t.add(g_time_s[i]);
    d.add(g_distance_mm[i]);
    p.add(g_pump_pwm[i]);
  }

  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void handleStart() {
  runAcquisitionCycle();     // blocks ~10 s, but keeps servicing HTTP internally
  handleStatus();            // respond with the cycle that just finished
}

void handleRoot() {
  server.send(200, "text/plain",
    "IOP device online. GET /status for the latest cycle, GET /start to trigger a new one.");
}

void setup() {
  Serial.begin(9600);
  Wire.begin();

  pinMode(PUMP_PIN, OUTPUT);
  analogWriteRange(1023);   // ESP8266 default is already 1023, kept explicit
  analogWrite(PUMP_PIN, 0);

  sensor.setTimeout(500);
  if (!sensor.init()) {
    Serial.println("Failed to detect and initialize VL53L0X!");
    while (1) { delay(1000); }
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("IP address: ");
  Serial.println(WiFi.localIP());

  server.on("/", handleRoot);
  server.on("/status", handleStatus);
  server.on("/start", handleStart);
  server.begin();
  Serial.println("HTTP server started");
}

void loop() {
  server.handleClient();

  if (g_runContinuous) {
    runAcquisitionCycle();   // repeats 10 s cycles automatically;
                              // /status always serves the most recent one
  }
}
