--!strict
-- Local Studio rehearsal, installed beside the rhythm staff in a copy of Place1.
local RunService = game:GetService("RunService")
if not RunService:IsStudio() then return end

local ContentProvider = game:GetService("ContentProvider")
local ContextActionService = game:GetService("ContextActionService")
local HttpService = game:GetService("HttpService")
local Players = game:GetService("Players")
local SoundService = game:GetService("SoundService")
local UserInputService = game:GetService("UserInputService")
local Staff = require(script.Parent:WaitForChild("RadialRhythmUI"))
local Judge = require(game.ReplicatedStorage.BandsBattle.RhythmJudge)
type Lane = "Z" | "X" | "C"
type Trial = {
	title: string, soundId: string, start: number, ["end"]: number, warning: number,
	impact: number, masterSeconds: number, approachSeconds: number, travelSeconds: number,
	notes: { { time: number, lane: number } },
}
local trial: Trial = HttpService:JSONDecode((script:WaitForChild("Trial") :: StringValue).Value)
local readAhead = 2.5
local clipStart = math.max(0, trial.start + trial.approachSeconds - readAhead)
local laneNames: { Lane } = { "Z", "X", "C" }
local view = Staff.create(Players.LocalPlayer:WaitForChild("PlayerGui") :: PlayerGui)
local header = view.screenGui:WaitForChild("Header")
local title = header:WaitForChild("Track") :: TextLabel
local artist = header:WaitForChild("Artist") :: TextLabel
title.Text = string.upper(trial.title)
artist.Text = "NORMAL GUITAR"
view.combo.Visible = false
view.accuracy.Visible = false
view.feedback.Text = ""
view.status.Text = "Loading the song…"

-- Follow the strike target when the highway resizes, leaving all three note lanes clear.
local strip = Instance.new("Frame")
strip.Name = "ShelterStrip"
strip.BackgroundTransparency = 1
strip.AnchorPoint = view.staff.AnchorPoint
strip.Position = view.staff.Position
strip.Size = view.staff.Size
strip.ZIndex = 30
strip.Parent = view.screenGui

local shelter = Instance.new("TextButton")
shelter.Name = "Shelter"
shelter.AnchorPoint = Vector2.new(0.5, 1)
shelter.Position = UDim2.new(view.laneTargets.Z.Position.X.Scale, 0, 0, -3)
shelter.Size = UDim2.fromOffset(132, 32)
shelter.BackgroundColor3 = Color3.fromRGB(255, 218, 145)
shelter.TextColor3 = Color3.fromRGB(22, 24, 30)
shelter.Font = Enum.Font.GothamBold
shelter.TextSize = 17
shelter.Visible = false
shelter.Parent = strip
local corner = Instance.new("UICorner")
corner.CornerRadius = UDim.new(0, 7)
corner.Parent = shelter

local music = Instance.new("Sound")
music.Name = "BlackenedCrownRehearsal"
music.SoundId = trial.soundId
music.Volume = 0.82
music.Parent = SoundService

local heads: { Frame } = {}
local judged: { [number]: boolean } = {}
local hits = 0
local arrival = math.huge
local playing = false
local loading = false
local labels: { [Lane]: TextButton } = {}
local expires: { [Lane]: number } = {}
local hitColor = Color3.fromRGB(160, 255, 195)
local missColor = Color3.fromRGB(255, 174, 167)

local function showResult(lane: Lane, result: string)
	local label = labels[lane]
	local color = if result == "HIT" then hitColor else missColor
	label.Text = `{lane}  {result}`
	label.TextColor3 = color
	local target = view.laneTargets[lane]
	target.BackgroundColor3 = color
	expires[lane] = os.clock() + 0.65
end

local function updateTargets(now: number)
	for lane, expiry in expires do
		local target = view.laneTargets[lane]
		local remaining = expiry - now
		if remaining <= 0 then
			expires[lane] = nil
			labels[lane].Text = lane
			labels[lane].TextColor3 = Staff.color(lane)
		end
		target.BackgroundTransparency = 1 - 0.4 * math.clamp((remaining - 0.4) / 0.25, 0, 1)
	end
end

local function move()
	local now = music.TimePosition
	if playing and now >= trial.warning and now < trial.impact and arrival == math.huge then
		arrival = now + trial.travelSeconds
	end
end

local function strike(lane: Lane)
	if not playing then return end
	local now = music.TimePosition
	local closest: number? = nil
	local distance = math.huge
	for i, note in trial.notes do
		local delta = math.abs(note.time - now)
		if judged[i] == nil and laneNames[note.lane + 1] == lane and delta < distance then
			closest, distance = i, delta
		end
	end
	if closest and distance <= Judge.goodWindow then
		judged[closest] = true
		heads[closest].Visible = false
		hits += 1
		view.score.Text = `{hits} / {#trial.notes}`
		showResult(lane, "HIT")
	else
		showResult(lane, "OFF BEAT")
	end
end

local keys: { [Enum.KeyCode]: Lane } = { [Enum.KeyCode.Z] = "Z", [Enum.KeyCode.X] = "X", [Enum.KeyCode.C] = "C" }
-- The default camera controls consume Left before unprocessed rhythm input.
ContextActionService:BindActionAtPriority("FirstDodgeShelter", function(_, state)
	local now = music.TimePosition
	if not playing or now < trial.warning or now >= trial.impact or UserInputService:GetFocusedTextBox() then
		return Enum.ContextActionResult.Pass
	end
	if state == Enum.UserInputState.Begin then move() end
	return Enum.ContextActionResult.Sink
end, false, Enum.ContextActionPriority.High.Value + 1, Enum.KeyCode.Left)
UserInputService.InputBegan:Connect(function(input, processed)
	if processed or UserInputService:GetFocusedTextBox() then return end
	local lane = keys[input.KeyCode]
	if lane then strike(lane) end
end)
shelter.Activated:Connect(move)
view.staff.Clef.Visible = false
for _, lane in laneNames do
	local target = view.laneTargets[lane]
	target.Key.Visible = false
	target.BackgroundTransparency = 1
	local label = Instance.new("TextButton")
	label.Name = lane .. "Result"
	label.AnchorPoint = Vector2.new(1, 0.5)
	local inset = target.Size.X.Offset / 2 + 6
	label.Position = UDim2.new(target.Position.X.Scale, -inset, target.Position.Y.Scale, 0)
	label.Size = UDim2.new(target.Position.X.Scale, -inset - 2, 0, target.Size.Y.Offset)
	local sizeLimit = Instance.new("UISizeConstraint")
	sizeLimit.MaxSize = Vector2.new(108, 40)
	sizeLimit.Parent = label
	label.BackgroundColor3 = Color3.fromRGB(12, 23, 33)
	label.AutoButtonColor = false
	label.BorderSizePixel = 0
	label.Text = lane
	label.TextColor3 = Staff.color(lane)
	label.Font = Enum.Font.GothamBold
	label.TextScaled = true
	local fontLimit = Instance.new("UITextSizeConstraint")
	fontLimit.MinTextSize = 7
	fontLimit.MaxTextSize = 19
	fontLimit.Parent = label
	label.ZIndex = 15
	label.Parent = view.staff
	labels[lane] = label
	local pad = Instance.new("TextButton")
	pad.Name = "Tap"
	pad.BackgroundTransparency = 1
	pad.Text = ""
	pad.Size = UDim2.fromScale(1, 1)
	pad.ZIndex = 15
	pad.Parent = target
	local function tap(input: InputObject)
		if input.UserInputType == Enum.UserInputType.Touch or input.UserInputType == Enum.UserInputType.MouseButton1 then strike(lane) end
	end
	pad.InputBegan:Connect(tap)
	label.InputBegan:Connect(tap)
end

local spawnX = 0
for i, note in trial.notes do
	local head = Staff.createNote(view, laneNames[note.lane + 1])
	spawnX = head.Position.X.Scale
	head.Size = UDim2.new(0.018, 0, 0.11, 0)
	head.Visible = false
	heads[i] = head
end

local function finish()
	playing = false
	music:Stop()
	for _, head in heads do head.Visible = false end
	shelter.Visible = false
	view.feedback.Text = if arrival <= trial.impact then "Pulse dodged" else "Pulse hit"
	local impactResult = ""
	for i, note in trial.notes do
		if math.abs(note.time - trial.impact) < 0.001 then
			impactResult = if judged[i] then "  ·  Hit the note at impact" else "  ·  Missed the note at impact"
			break
		end
	end
	view.status.Text = `Guitar {hits} / {#trial.notes}{impactResult}`
	view.progress.Size = UDim2.fromScale(1, 1)
	view.replay.Text = "PLAY AGAIN"
	view.replay.Visible = true
end

RunService.RenderStepped:Connect(function()
	updateTargets(os.clock())
	if not playing then return end
	local now = music.TimePosition
	view.progress.Size = UDim2.fromScale(math.clamp((now - clipStart) / (trial["end"] - clipStart), 0, 1), 1)
	for i, note in trial.notes do
		if judged[i] == nil then
			local untilNote = note.time - now
			local lane = laneNames[note.lane + 1]
			local head = heads[i]
			if untilNote < -Judge.goodWindow then
				judged[i] = false
				head.Visible = false
				showResult(lane, "MISS")
			elseif untilNote <= readAhead then
				local strikePos = view.laneTargets[lane].Position
				local x = strikePos.X.Scale + (spawnX - strikePos.X.Scale) * untilNote / readAhead
				head.Position = UDim2.fromScale(x, strikePos.Y.Scale)
				head.Visible = true
			end
		end
	end
	if now >= trial["end"] then finish() return end
	shelter.Visible = now >= trial.warning and now < trial.impact + 1.2
	if shelter.Visible then
		shelter.Text = if now >= trial.impact then (if arrival <= trial.impact then "Dodged" else "Pulse hit")
			elseif arrival <= now then "In shelter" elseif arrival < math.huge then "Moving…" else "←  SHELTER"
	end
end)

local function ready()
	if loading or playing then return end
	loading = true
	view.replay.Visible = false
	local fetched = false
	local ok = pcall(function()
		ContentProvider:PreloadAsync({ music }, function(_, status)
			fetched = status == Enum.AssetFetchStatus.Success
		end)
	end)
	local deadline = os.clock() + 5
	while ok and fetched and not music.IsLoaded and os.clock() < deadline do task.wait(0.05) end
	loading = false
	if not ok or not music.IsLoaded or math.abs(music.TimeLength - trial.masterSeconds) > 0.25 then
		view.status.Text = "Could not load the matching master. Check audio access and retry."
		view.replay.Text = "RETRY AUDIO"
	else
		view.status.Text = "Z / X / C to play guitar   ·   ← to move to shelter"
		view.replay.Text = "START REHEARSAL"
	end
	view.replay.Visible = true
end

view.score.Text = `0 / {#trial.notes}`
view.replay.Activated:Connect(function()
	if loading or playing then return end
	if view.replay.Text == "RETRY AUDIO" then ready() return end
	table.clear(judged)
	updateTargets(math.huge)
	hits, arrival = 0, math.huge
	view.score.Text = `0 / {#trial.notes}`
	view.progress.Size = UDim2.fromScale(0, 1)
	view.feedback.Text = ""
	view.status.Text = "Z / X / C to play guitar"
	view.replay.Visible = false
	music.TimePosition = clipStart
	music:Play()
	playing = true
end)
ready()
