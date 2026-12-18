export const FPS = 25
export const N_INPUT_FRAMES = 10
export const N_INTENTION_FRAMES = 25
export const N_FRAME_SOURCE = 50
export const N_LABEL_FRAMES = 300
export const N_PREDICTED_FRAMES = 280
export const N_CLASSES = 8
export const N_JOINTS = 32
export const POSE_DIM = 96
export const NOISE_DIM = 32

export const LABEL_COLORS = [
  '#f97316',
  '#60a5fa',
  '#34d399',
  '#f472b6',
  '#fbbf24',
  '#a78bfa',
  '#2dd4bf',
  '#fb7185',
]

// Rough hints from the S5 cluster labels and action names in Human3.6M.
// Clusters describe lower-body motion, not full-body action names.
export const CLUSTER_INFO = [
  { name: 'Seated activity', evidence: 'eating 58%, sitting 51%, phoning 47%' },
  { name: 'Standing still', evidence: 'directions 87%, greeting 70%, discussion 64%' },
  { name: 'Sit-down (rare)', evidence: 'mostly sittingdown; 1.7% of frames' },
  { name: 'Standing motion', evidence: 'walkingdog 27%, posing 26%, purchases 21%' },
  { name: 'Walking', evidence: 'walking 98%, walkingtogether 92%' },
  { name: 'Seated posture', evidence: 'sitting 31%, smoking 8%' },
  { name: 'Sitting down', evidence: 'sittingdown 46%, smoking 10%' },
  { name: 'Bending / photo', evidence: 'takingphoto 40%, sittingdown 23%' },
]

// Same 32-joint Human3.6M fixed skeleton as scripts/make_visualization.py
export const BONES = [
  [1, 2], [2, 3], [3, 4], [4, 5],
  [6, 7], [7, 8], [8, 9], [9, 10],
  [0, 1], [0, 6],
  [6, 17], [17, 18], [18, 19], [19, 20], [20, 21], [21, 22],
  [1, 25], [25, 26], [26, 27], [27, 28], [28, 29], [29, 30],
  [24, 25], [24, 17], [24, 14], [14, 15],
]
