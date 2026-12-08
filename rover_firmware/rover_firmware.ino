/* ============================================================================
   Tea rover - spray controller
   ESP32 + BTS7960 drive + ESP32Servo nozzle sweep + relay pump + 4 limit switches

   The laptop runs the leaf classifier (rover_bridge.py). When it sees a
   diseased leaf it sends one line over USB serial and this sketch does the
   rest: stop the wheels, open the pump, sweep the nozzle for the time the
   disease calls for, close the pump, and carry on.

   WHAT CHANGED FROM THE SERIAL-MONITOR SKETCH
   -------------------------------------------
   1. Nothing blocks any more. The old servoRunTime() sat in delay() for the
      whole spray, so for 15-30 seconds the board could not read serial or look
      at a limit switch. Here the spray is a state machine stepped by loop(),
      so "abort" still works mid-spray and the wheels stay commanded-stopped
      the entire time rather than merely not-commanded.
   2. The limit switches cannot restart the wheels while the rover is stopped
      or spraying. In the old sketch checkLimitSwitches() called motorForward()
      on every pass of loop() whenever a switch was held, so a "stop" was
      undone a few milliseconds later if the rover had come to rest on one -
      and the wheels would start up again the instant a spray ended.
   3. The wheels are switched off at the BTS7960's ENABLE pins during a spray,
      not merely given a PWM duty of zero. Holding REN/LEN permanently HIGH
      left the bridges live, so any stray duty moved the rover.
   4. The servo and the motor PWM no longer share an LEDC timer, which is what
      a sweep stuck at one end means. Two things caused that sharing:
      the servo was detached while idle, handing its channel to the motor's
      analogWrite(), and stopMotor() was called inside the sweep loop, putting
      two analogWrite() calls every 15 ms straight into the servo's timing.
      Now the servo keeps its channel for the whole run, allocateTimer(0)
      reserves a timer for it, and the only motor call in a spray cycle is the
      one digital enable-pin write at the start.
   5. Three diseases, three lengths: stop1 10 s, stop2 15 s, stop3 20 s. The
      old sketch had two, at 15 s and 30 s.
   6. Every reply is prefixed - OK / EVT / ERR / STATE - so the Python bridge
      can parse them instead of guessing. Typing commands by hand in the
      Serial Monitor still works exactly as before.

   COMMANDS (115200 baud, newline ending, case-insensitive)
   -------------------------------------------------------
     start            drive forward
     reverse          drive backward
     stop             stop the wheels
     speed <0-255>    set PWM duty
     stop1            stop + spray for 10 s   (disease 1, algal leaf)
     stop2            stop + spray for 15 s   (disease 2, brown blight)
     stop3            stop + spray for 20 s   (disease 3, tea mosquito bug)
     spray <ms>       stop + spray for <ms> milliseconds
     sweep <ms>       sweep the nozzle with NO pump - a dry test that the
                      servo really is crossing side to side
     abort            cancel a spray at once, pump off
     status           print one STATE line
     ping             replies PONG - the bridge uses this to find the board
   ========================================================================= */

#include <ESP32Servo.h>

// ================= PINS =================
#define SERVO_PIN 13

// BTS7960
#define RPWM_PIN 25
#define LPWM_PIN 26
#define REN_PIN 18
#define LEN_PIN 19

// Pump relay
#define PUMP_PIN 23

// Limit switches (NC wiring: not pressed = LOW, pressed = HIGH)
#define FWD_LS1 32
#define FWD_LS2 33
#define REV_LS1 14
#define REV_LS2 27

// ================= TUNING =================
// Three diseases, three spray lengths. The laptop normally sends an exact
// "spray <ms>", so these are what you get when you type stop1/stop2/stop3 by
// hand, and they are the defaults the bridge uses.
#define SPRAY_MS_DISEASE_1 10000UL   // "stop1"  algal leaf
#define SPRAY_MS_DISEASE_2 15000UL   // "stop2"  brown blight
#define SPRAY_MS_DISEASE_3 20000UL   // "stop3"  tea mosquito bug
#define SPRAY_MS_MAX       60000UL   // refuse anything longer: a corrupted
                                     // number must never leave the pump open
// The nozzle sweeps MIN -> MAX -> MIN -> ... for the whole spray, without
// pausing at either end. At 2 degrees every 15 ms a full pass takes about
// 1.4 s, so a 10 s spray is roughly seven passes. Narrow the arc here if the
// nozzle does not need all 180 degrees.
#define SERVO_MIN_DEG    0
#define SERVO_MAX_DEG  180
#define SERVO_STEP_DEG   2           // sweep granularity
#define SERVO_STEP_MS   15           // ms between steps -> ~1.4 s per pass
#define SERVO_PARK_DEG  90
#define DEBOUNCE_MS 100

// Let go of the servo between sprays? 0 keeps it attached for the whole run,
// which is what stops it fighting the motor PWM for an LEDC timer. Set it to 1
// only if the parked servo buzzes and that bothers you more than the risk.
#define SERVO_DETACH_WHEN_IDLE 0

// Should the rover carry on driving once it has finished spraying?
// 1 = resume the direction it was going in, 0 = stay stopped and wait for the
// laptop (or you) to send "start".
#define RESUME_AFTER_SPRAY 1

// Which way a limit switch sends the rover. This mirrors the original sketch:
// a FWD_LS closing commands forward, a REV_LS closing commands reverse, which
// is right when the switches sit at the END OPPOSITE the travel they ask for
// (the switch at the back end turns the rover forward again). If your switches
// are at the end they are named after, so that the rover drives INTO them,
// set this to 1 and they will reverse the rover out instead.
#define LIMIT_SWITCHES_REVERSE_TRAVEL 0

Servo myServo;

// ================= STATE =================
enum Mode { MODE_IDLE, MODE_FORWARD, MODE_REVERSE, MODE_SPRAY };

Mode mode = MODE_IDLE;
Mode modeBeforeSpray = MODE_IDLE;   // so the rover can pick up where it left off

int motorSpeed = 32;

bool pumpThisCycle = true;          // "sweep" runs the nozzle with no pump
unsigned long sweepCount = 0;       // passes completed, reported when done

unsigned long sprayEndsAt = 0;
unsigned long sprayTotalMs = 0;
unsigned long servoNextStepAt = 0;
int servoAngle = SERVO_PARK_DEG;
int servoDir = SERVO_STEP_DEG;

// ===================================================
void setup()
{
  Serial.begin(115200);

  // Servo.
  // allocateTimer() hands the servo library LEDC timer 0 and keeps it there.
  // Without this, attaching the servo can land on the same LEDC timer that
  // analogWrite() is using for the motor PWM pins and start driving them -
  // which is exactly why the wheels crept during a spray.
  ESP32PWM::allocateTimer(0);
  myServo.setPeriodHertz(50);
  myServo.attach(SERVO_PIN, 500, 2400);
  myServo.write(SERVO_PARK_DEG);
  delay(1000);
#if SERVO_DETACH_WHEN_IDLE
  myServo.detach();
#endif
  // The servo now holds its LEDC channel for the whole run. Detaching it here
  // handed that channel back, the motor's analogWrite() took it, and the next
  // attach landed on a timer already running at the motor's 1 kHz instead of
  // the servo's 50 Hz - which pushed the nozzle to one end and left it there.

  // BTS7960.
  // The enable pins start LOW, which disables both half-bridges. They go HIGH
  // only while the rover is meant to be driving. See stopMotor().
  pinMode(RPWM_PIN, OUTPUT);
  pinMode(LPWM_PIN, OUTPUT);
  pinMode(REN_PIN, OUTPUT);
  pinMode(LEN_PIN, OUTPUT);
  digitalWrite(REN_PIN, LOW);
  digitalWrite(LEN_PIN, LOW);

  // Pump relay
  pinMode(PUMP_PIN, OUTPUT);
  pumpOff();

  // Limit switches
  pinMode(FWD_LS1, INPUT_PULLUP);
  pinMode(FWD_LS2, INPUT_PULLUP);
  pinMode(REV_LS1, INPUT_PULLUP);
  pinMode(REV_LS2, INPUT_PULLUP);

  stopMotor();
  mode = MODE_IDLE;

  Serial.println("EVT READY tea-rover");
  printState();
}

// ===================================================
void loop()
{
  readSerial();
  stepSpray();            // does nothing unless a spray is running
  checkLimitSwitches();   // ignored while idle or spraying
}

// ===================================================
// SERIAL
// ===================================================
void readSerial()
{
  if (!Serial.available())
    return;

  String cmd = Serial.readStringUntil('\n');
  cmd.trim();

  if (cmd.length() == 0)
    return;

  if (cmd.equalsIgnoreCase("start"))
  {
    if (mode == MODE_SPRAY)
    {
      Serial.println("ERR busy spraying - send abort first");
      return;
    }
    motorForward();
    mode = MODE_FORWARD;
    Serial.println("OK start");
  }
  else if (cmd.equalsIgnoreCase("reverse"))
  {
    if (mode == MODE_SPRAY)
    {
      Serial.println("ERR busy spraying - send abort first");
      return;
    }
    motorReverse();
    mode = MODE_REVERSE;
    Serial.println("OK reverse");
  }
  else if (cmd.equalsIgnoreCase("stop"))
  {
    if (mode == MODE_SPRAY)
      endSpray("stop");
    stopMotor();
    mode = MODE_IDLE;
    Serial.println("OK stop");
  }
  else if (cmd.equalsIgnoreCase("stop1"))
  {
    beginSpray(SPRAY_MS_DISEASE_1);
  }
  else if (cmd.equalsIgnoreCase("stop2"))
  {
    beginSpray(SPRAY_MS_DISEASE_2);
  }
  else if (cmd.equalsIgnoreCase("stop3"))
  {
    beginSpray(SPRAY_MS_DISEASE_3);
  }
  else if (cmd.startsWith("sweep") || cmd.startsWith("SWEEP"))
  {
    // Same motion, no pump: the dry way to check the nozzle really is
    // crossing side to side rather than sitting at one end.
    long ms = cmd.substring(5).toInt();
    if (ms <= 0)
      ms = 10000;
    if ((unsigned long)ms > SPRAY_MS_MAX)
      Serial.println("ERR sweep too long");
    else
      beginSweepOnly((unsigned long)ms);
  }
  else if (cmd.startsWith("spray") || cmd.startsWith("SPRAY"))
  {
    long ms = cmd.substring(5).toInt();
    if (ms <= 0)
      Serial.println("ERR spray needs a positive number of milliseconds");
    else if ((unsigned long)ms > SPRAY_MS_MAX)
    {
      Serial.print("ERR spray capped at ");
      Serial.println(SPRAY_MS_MAX);
    }
    else
      beginSpray((unsigned long)ms);
  }
  else if (cmd.equalsIgnoreCase("abort"))
  {
    if (mode == MODE_SPRAY)
    {
      endSpray("abort");
      Serial.println("OK abort");
    }
    else
    {
      stopMotor();
      mode = MODE_IDLE;
      Serial.println("OK abort (was not spraying)");
    }
  }
  else if (cmd.startsWith("speed") || cmd.startsWith("SPEED"))
  {
    int newSpeed = cmd.substring(5).toInt();
    if (newSpeed >= 0 && newSpeed <= 255)
    {
      motorSpeed = newSpeed;
      if (mode == MODE_FORWARD)
        motorForward();          // apply at once if already rolling
      else if (mode == MODE_REVERSE)
        motorReverse();
      Serial.print("OK speed ");
      Serial.println(motorSpeed);
    }
    else
      Serial.println("ERR speed must be 0-255");
  }
  else if (cmd.equalsIgnoreCase("status"))
  {
    printState();
  }
  else if (cmd.equalsIgnoreCase("ping"))
  {
    Serial.println("PONG tea-rover");
  }
  else
  {
    Serial.print("ERR unknown command: ");
    Serial.println(cmd);
  }
}

// ===================================================
// SPRAY CYCLE - stop wheels, pump on, nozzle sweeping, all at once
// ===================================================
void beginSpray(unsigned long ms)      { beginCycle(ms, true); }
void beginSweepOnly(unsigned long ms)  { beginCycle(ms, false); }

void beginCycle(unsigned long ms, bool withPump)
{
  if (mode == MODE_SPRAY)
  {
    Serial.println("ERR already spraying");
    return;
  }

  modeBeforeSpray = mode;
  pumpThisCycle = withPump;

  // Wheels off, in hardware, before anything else moves. The enable pins are
  // plain digital outputs, so unlike the PWM duty they are not something the
  // servo can disturb - which is why this is the only motor call in the whole
  // cycle. Re-asserting it inside the sweep loop was what broke the sweep.
  stopMotor();
  mode = MODE_SPRAY;

#if SERVO_DETACH_WHEN_IDLE
  myServo.attach(SERVO_PIN, 500, 2400);
#endif
  servoAngle = SERVO_MIN_DEG;
  servoDir = SERVO_STEP_DEG;
  sweepCount = 0;
  myServo.write(servoAngle);
  servoNextStepAt = millis() + SERVO_STEP_MS;

  if (withPump)
    pumpOn();                  // pump and sweep run together for the whole time

  sprayTotalMs = ms;
  sprayEndsAt = millis() + ms;

  Serial.print(withPump ? "EVT SPRAY_START " : "EVT SWEEP_START ");
  Serial.println(ms);
}

// One step of the sweep. Called from loop(), so the nozzle keeps crossing back
// and forth for the whole duration: at either end the direction flips and it
// sets off the other way, it never stops at an end and it never parks until
// the time is up.
void stepSpray()
{
  if (mode != MODE_SPRAY)
    return;

  unsigned long now = millis();

  if ((long)(now - sprayEndsAt) >= 0)
  {
    endSpray("done");
    return;
  }

  if ((long)(now - servoNextStepAt) < 0)
    return;

  servoAngle += servoDir;

  if (servoAngle >= SERVO_MAX_DEG)
  {
    servoAngle = SERVO_MAX_DEG;
    servoDir = -SERVO_STEP_DEG;    // turn round and head back
    sweepCount++;
  }
  else if (servoAngle <= SERVO_MIN_DEG)
  {
    servoAngle = SERVO_MIN_DEG;
    servoDir = SERVO_STEP_DEG;     // and back again
    sweepCount++;
  }

  myServo.write(servoAngle);
  servoNextStepAt = now + SERVO_STEP_MS;
}

void endSpray(const char *why)
{
  pumpOff();                   // pump off first - it is the wet one

  myServo.write(SERVO_PARK_DEG);
  delay(60);                   // long enough for the park pulse to go out
#if SERVO_DETACH_WHEN_IDLE
  myServo.detach();
#endif

  // The sweep count is the honest answer to "did the nozzle actually move?" -
  // a one-sided servo reports 0 or 1 here while a healthy 10 s spray reports
  // about 7. It shows up in the bridge's activity log.
  Serial.print(pumpThisCycle ? "EVT SPRAY_DONE " : "EVT SWEEP_DONE ");
  Serial.print(why);
  Serial.print(" sweeps=");
  Serial.println(sweepCount);

  // Only a spray that ran its course hands the wheels back. An abort or a
  // stop leaves the rover standing still, which is what both words mean.
  if (RESUME_AFTER_SPRAY && strcmp(why, "done") == 0 &&
      (modeBeforeSpray == MODE_FORWARD || modeBeforeSpray == MODE_REVERSE))
  {
    mode = modeBeforeSpray;
    if (mode == MODE_FORWARD)
      motorForward();
    else
      motorReverse();
    Serial.println("EVT RESUME");
  }
  else
  {
    stopMotor();
    mode = MODE_IDLE;
  }

  modeBeforeSpray = MODE_IDLE;
}

// ===================================================
// MOTORS
// ===================================================
// The BTS7960's two enable pins are the real off switch. With them LOW both
// half-bridges are disconnected and the motors cannot turn whatever appears on
// RPWM/LPWM. Holding them HIGH all the time - as the original sketch did -
// means the wheels are only ever as stopped as the PWM duty happens to be,
// and a stray duty from an LEDC channel being reassigned is enough to move
// them. Every spray now runs with the bridges disabled.
void motorsEnable(bool on)
{
  digitalWrite(REN_PIN, on ? HIGH : LOW);
  digitalWrite(LEN_PIN, on ? HIGH : LOW);
}

void motorForward()
{
  motorsEnable(true);
  analogWrite(RPWM_PIN, motorSpeed);
  analogWrite(LPWM_PIN, 0);
}

void motorReverse()
{
  motorsEnable(true);
  analogWrite(RPWM_PIN, 0);
  analogWrite(LPWM_PIN, motorSpeed);
}

void stopMotor()
{
  analogWrite(RPWM_PIN, 0);
  analogWrite(LPWM_PIN, 0);
  motorsEnable(false);
}

// ===================================================
// PUMP
// ===================================================
void pumpOn()  { digitalWrite(PUMP_PIN, HIGH); }
void pumpOff() { digitalWrite(PUMP_PIN, LOW); }

// ===================================================
// LIMIT SWITCHES
// NC wiring: not pressed = LOW, pressed = HIGH
// Edge triggered, so a switch the rover is resting on does not re-command the
// motor on every pass of loop().
// ===================================================
void checkLimitSwitches()
{
  static unsigned long debounceTimer = 0;
  static bool lastFwd = false, lastRev = false;
  static bool settledFwd = false, settledRev = false;

  // While idle or spraying the switches are read but not acted on. This is the
  // guard that keeps a spray from being cut short, and a "stop" from undoing
  // itself when the rover happens to be resting against a switch.
  bool live = (mode == MODE_FORWARD || mode == MODE_REVERSE);

  bool fwdPressed = (digitalRead(FWD_LS1) == HIGH) || (digitalRead(FWD_LS2) == HIGH);
  bool revPressed = (digitalRead(REV_LS1) == HIGH) || (digitalRead(REV_LS2) == HIGH);

  if (fwdPressed != lastFwd || revPressed != lastRev)
  {
    debounceTimer = millis();
    lastFwd = fwdPressed;
    lastRev = revPressed;
    return;
  }

  if ((millis() - debounceTimer) < DEBOUNCE_MS)
    return;

  // Act once per change, on the settled reading.
  if (fwdPressed != settledFwd)
  {
    settledFwd = fwdPressed;
    if (fwdPressed && live)
    {
      if (LIMIT_SWITCHES_REVERSE_TRAVEL)
      {
        motorReverse();
        mode = MODE_REVERSE;
        Serial.println("EVT LIMIT fwd -> reverse");
      }
      else
      {
        motorForward();
        mode = MODE_FORWARD;
        Serial.println("EVT LIMIT fwd -> forward");
      }
    }
  }

  if (revPressed != settledRev)
  {
    settledRev = revPressed;
    if (revPressed && live)
    {
      if (LIMIT_SWITCHES_REVERSE_TRAVEL)
      {
        motorForward();
        mode = MODE_FORWARD;
        Serial.println("EVT LIMIT rev -> forward");
      }
      else
      {
        motorReverse();
        mode = MODE_REVERSE;
        Serial.println("EVT LIMIT rev -> reverse");
      }
    }
  }
}

// ===================================================
void printState()
{
  const char *name = "idle";
  if (mode == MODE_FORWARD) name = "forward";
  else if (mode == MODE_REVERSE) name = "reverse";
  else if (mode == MODE_SPRAY) name = "spraying";

  unsigned long remain = 0;
  if (mode == MODE_SPRAY && (long)(sprayEndsAt - millis()) > 0)
    remain = sprayEndsAt - millis();

  Serial.print("STATE mode=");
  Serial.print(name);
  Serial.print(" speed=");
  Serial.print(motorSpeed);
  Serial.print(" pump=");
  Serial.print(digitalRead(PUMP_PIN) == HIGH ? "on" : "off");
  Serial.print(" bridges=");   // the wheels' real on/off, not just the duty
  Serial.print(digitalRead(REN_PIN) == HIGH ? "live" : "off");
  Serial.print(" spray_remaining_ms=");
  Serial.println(remain);
}
