// jelly_readout.ino  -  readout for the jelly fingertip, Arduino Nano R4.
//
// What it does
//   Drives one electrode pair at a time with a short pulse in each direction (so the average
//   current through the gel is zero) and reads the voltage at all 8 electrodes with the 14-bit ADC.
//   Also reads the HX711 load cell amplifier, and a BME280 when I enable it.
//
// Wiring
//   Electrode E0..E7  ->  A0..A7 directly  AND  through a 100 k resistor each to D2..D9
//   HX711 DT -> D10,  HX711 SCK -> D11,  HX711 VCC -> 5V,  GND -> GND
//   BME280 (optional) on the Qwiic socket
//
// Serial commands (115200 baud, one character each)
//   F  one full frame:   F,<ms>,<load cell raw>,<224 numbers>   28 pairs x 8 electrodes
//   Q  one quick frame:  Q,<ms>,<load cell raw>,<32 numbers>    4 opposite pairs x 8 electrodes
//   L  load cell only:   L,<ms>,<load cell raw>
//   E  environment:      E,<ms>,<temp C>,<humidity %>           (nan,nan if no BME280)
//   I  info line
// Each number in a frame is (reading with pair driven a->b) minus (reading with pair driven b->a),
// summed over NAVG samples.

#define USE_BME280 0          // set to 1 after installing the "Adafruit BME280 Library"
#define BME_ADDR 0x77         // SparkFun and Adafruit boards: 0x77.  Pimoroni: 0x76

#if USE_BME280
#include <Wire.h>
#include <Adafruit_BME280.h>
Adafruit_BME280 bme;
bool bmeOk = false;
#endif

const uint8_t N = 8;
const uint8_t DRIVE[N] = {2, 3, 4, 5, 6, 7, 8, 9};
const uint8_t SENSE[N] = {A0, A1, A2, A3, A4, A5, A6, A7};
const uint8_t HX_DT = 10, HX_SCK = 11;

const uint16_t SETTLE_US = 800;   // wait after switching the drive before reading
const uint8_t  NAVG = 2;          // ADC samples summed per electrode

const uint8_t QUICK[4][2] = {{0, 4}, {1, 5}, {2, 6}, {3, 7}};

long hxLast = 0;

void floatAll() {
  for (uint8_t i = 0; i < N; i++) pinMode(DRIVE[i], INPUT);
}

void drivePair(uint8_t hi, uint8_t lo) {
  digitalWrite(DRIVE[hi], HIGH);
  pinMode(DRIVE[hi], OUTPUT);
  digitalWrite(DRIVE[hi], HIGH);
  digitalWrite(DRIVE[lo], LOW);
  pinMode(DRIVE[lo], OUTPUT);
  digitalWrite(DRIVE[lo], LOW);
}

void readAll(long *v) {
  for (uint8_t i = 0; i < N; i++) {
    analogRead(SENSE[i]);                 // first read after a channel change is thrown away
    long s = 0;
    for (uint8_t k = 0; k < NAVG; k++) s += analogRead(SENSE[i]);
    v[i] = s;
  }
}

// one pair, both polarities, equal time each way
void measurePair(uint8_t a, uint8_t b) {
  long p[N], m[N];
  drivePair(a, b);
  delayMicroseconds(SETTLE_US);
  readAll(p);
  drivePair(b, a);
  delayMicroseconds(SETTLE_US);
  readAll(m);
  pinMode(DRIVE[a], INPUT);
  pinMode(DRIVE[b], INPUT);
  for (uint8_t i = 0; i < N; i++) {
    Serial.print(',');
    Serial.print(p[i] - m[i]);
  }
}

// HX711: 24 bits, then one extra clock pulse selects channel A at gain 128 for the next reading
bool hxReady() { return digitalRead(HX_DT) == LOW; }

long hxRead() {
  long v = 0;
  noInterrupts();
  for (uint8_t i = 0; i < 24; i++) {
    digitalWrite(HX_SCK, HIGH);
    delayMicroseconds(1);
    v = (v << 1) | (digitalRead(HX_DT) ? 1 : 0);
    digitalWrite(HX_SCK, LOW);
    delayMicroseconds(1);
  }
  digitalWrite(HX_SCK, HIGH);
  delayMicroseconds(1);
  digitalWrite(HX_SCK, LOW);
  interrupts();
  if (v & 0x800000L) v -= 0x1000000L;     // sign extend 24 bits
  return v;
}

void hxUpdate() { if (hxReady()) hxLast = hxRead(); }

// wait for a fresh load cell sample (up to 150 ms) so force and frame line up
void hxFresh() {
  unsigned long t0 = millis();
  while (!hxReady() && millis() - t0 < 150) { }
  hxUpdate();
}

void sendHeader(char tag) {
  Serial.print(tag);
  Serial.print(',');
  Serial.print(millis());
  Serial.print(',');
  Serial.print(hxLast);
}

void fullFrame() {
  hxFresh();                              // newest force sample, taken just before the scan
  sendHeader('F');
  for (uint8_t a = 0; a < N; a++)
    for (uint8_t b = a + 1; b < N; b++)
      measurePair(a, b);
  Serial.println();
}

void quickFrame() {
  hxUpdate();
  sendHeader('Q');
  for (uint8_t k = 0; k < 4; k++) measurePair(QUICK[k][0], QUICK[k][1]);
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(14);
  floatAll();
  pinMode(HX_SCK, OUTPUT);
  digitalWrite(HX_SCK, LOW);
  pinMode(HX_DT, INPUT);
#if USE_BME280
  Wire1.begin();
  bmeOk = bme.begin(BME_ADDR, &Wire1);
#endif
}

void loop() {
  hxUpdate();
  if (!Serial.available()) return;
  char c = Serial.read();
  if (c == 'F') fullFrame();
  else if (c == 'Q') quickFrame();
  else if (c == 'L') { hxFresh(); sendHeader('L'); Serial.println(); }
  else if (c == 'E') {
    Serial.print("E,");
    Serial.print(millis());
#if USE_BME280
    if (bmeOk) {
      Serial.print(',');
      Serial.print(bme.readTemperature(), 2);
      Serial.print(',');
      Serial.println(bme.readHumidity(), 2);
    } else Serial.println(",nan,nan");
#else
    Serial.println(",nan,nan");
#endif
  }
  else if (c == 'I') Serial.println("I,jelly_readout,8 electrodes,28 pairs,14 bit");
}
