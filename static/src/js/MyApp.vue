<script setup>
console.log("This is my Vue.js code for the client side of the application.");
import { inject, onMounted, onUnmounted, ref, watch } from "vue"

console.log('Before wsClient injection'); 
const wsClient = inject("wsClient");
console.log('After wsClient injection:', wsClient); 

const bins = ref(5);

const file_input = ref(null);

const column_options = ref([]);

const selected_column = ref(null);

const viewId = ref(null);

// error_message mirrors the server, which only sends changes, so problems found in the browser are kept apart
const error_message = ref("");
const client_error = ref("");

// Measured: a 200 MB file loads in 15 s, a 300 MB one freezes the page and never arrives.
// This is also Django's default upload limit, so a stored dataset normally fits.
const MAX_FILE_MB = 100;

wsClient.getRemote().Trame.getState().then((s) => {
    viewId.value = s.state.viewId;
    // Initial load of column_options
    column_options.value = s.state.column_options || [];
    //console.log("Initial column options from server state:", column_options.value);
    bins.value = s.state.bins || 5;
    error_message.value = s.state.error_message;
    console.log("Initial bins from server state:", bins.value);
});

// The server pushes only the keys it changed, such as the columns of an uploaded file
wsClient.getRemote().Trame.subscribeToStateUpdate(([state]) => {
    if (state.column_options) column_options.value = state.column_options;
    if (state.selected_column) selected_column.value = state.selected_column;
    if ("error_message" in state) error_message.value = state.error_message;
});

wsClient.onConnectionClose(() => {
    client_error.value = "The connection to the visualization server was lost. Reload the page to try again.";
});

// The Add Workspace dialog hands over a stored dataset as a File. preventDefault tells it that someone is listening.
function onLoadFile(event) {
    event.preventDefault();
    file_input.value = event.detail;
}
onMounted(() => window.addEventListener("neurobazaar:load-file", onLoadFile));
onUnmounted(() => window.removeEventListener("neurobazaar:load-file", onLoadFile));

watch(
    bins,
    async (newVal, oldVal) => {
        console.log("bins changed from", oldVal, "to", newVal);
        const s = await wsClient.getRemote().Trame.getState();
        if (s.state.bins !== newVal) {
            console.log("Updating state...");
            await wsClient.getRemote().Trame.updateState([
                { key: "bins", value: newVal }
            ]);
            console.log("State updated with new bins value:", newVal);
        } else {
            console.log("No need to update state. Bins value is the same.");
        }
    },
    { deep: true }
);

watch(
    file_input,
    async (value) => {
        if (!value) return;
        client_error.value = "";
        if (value.size > MAX_FILE_MB * 1024 * 1024) {
            client_error.value = `This file is larger than ${MAX_FILE_MB} MB, the most the histogram can load.`;
            return;
        }
        try {
            const fileData = await value.arrayBuffer();
            const base64Data = btoa(new Uint8Array(fileData).reduce((data, byte) => data + String.fromCharCode(byte), ''));
            await wsClient.getRemote().Trame.trigger("load_file", [base64Data]);
        } catch (error) {
            console.error("Loading a file failed:", error);
            client_error.value = "The file could not be loaded into the histogram.";
        }
    }
)

watch(
    selected_column,
    (value) => {
        wsClient.getRemote().Trame.updateState([
            { key: "selected_column", value }
        ]);
    }
)
</script>

<template>
    <div id="app">
        <vtk-remote-view
            v-if="viewId"
            :viewId="viewId"
            :wsClient="wsClient"
            class="view"
        />
        <v-alert v-if="client_error || error_message" type="error" :icon="false" class="message">{{ client_error || error_message }}</v-alert>
        <div class="select-file-container">
            <v-slider
                v-model.number="bins"
                min="1"
                max="100"
                step="1"
                label="Number of Bins"
                class="slider"
            />
            <v-select
                v-model="selected_column"
                :items="column_options"
                label="Select Column"
                class="select"
            />
            <v-file-input
                v-model="file_input"
                label="Upload CSV"
                accept=".csv"
                class="file-input"
            />
        </div>
    </div>
</template>

<style scoped>
#app {
    display: flex;
    flex-direction: column-reverse;
    align-items: center;
    height: 50vh;
    width: 50vw;
    margin: auto;
}

.view {
    flex: 1;
    min-height: 0;
    width: 100%;
}

.message {
    flex: none;
    width: 100%;
}

.select-file-container {
    width: 100%;
    display: flex;
    flex-direction: row-reverse;
}

.file-input {
    margin-left: 20px;
}

.select {
    margin-left: 10px;
}

.slider {
    margin-left: 10px;
}
</style>