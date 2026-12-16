
"use strict";

const DB_NAME = "RoleplaySpaceDB";
const DB_VERSION = 1;
const STORE_NAME = "characters";

const STORAGE_KEYS = {
    characters: "roleplay_space_characters",
    conversations: "roleplay_space_conversations"
};

const MAX_DESCRIPTION = 3000;
const MAX_IMAGE_SIZE = 5 * 1024 * 1024;
const ALLOWED_IMAGE_TYPES = [
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif"
];

let database = null;
let currentImage = null;
let currentImageURL = null;

// --------------------------------------------------
// DATABASE
// --------------------------------------------------

function openDatabase() {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(DB_NAME, DB_VERSION);

        request.onupgradeneeded = () => {
            const db = request.result;

            if (!db.objectStoreNames.contains(STORE_NAME)) {
                const store = db.createObjectStore(STORE_NAME, {
                    keyPath: "id"
                });

                store.createIndex("name", "name", {
                    unique: false
                });

                store.createIndex("createdAt", "createdAt", {
                    unique: false
                });
            }
        };

        request.onsuccess = () => {
            database = request.result;

            database.onversionchange = () => {
                database.close();
                database = null;
            };

            resolve(database);
        };

        request.onerror = () => {
            reject(request.error);
        };

        request.onblocked = () => {
            reject(new Error("Database upgrade blocked by another tab."));
        };
    });
}

function getStore(mode = "readonly") {
    if (!database) {
        throw new Error("Database is not initialized.");
    }

    return database
        .transaction(STORE_NAME, mode)
        .objectStore(STORE_NAME);
}

function databaseRequest(request) {
    return new Promise((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
}

async function getAllCharacters() {
    return databaseRequest(getStore().getAll());
}

async function getCharacter(id) {
    return databaseRequest(getStore().get(id));
}

async function saveCharacter(character) {
    return databaseRequest(
        getStore("readwrite").put(character)
    );
}

async function removeCharacter(id) {
    return databaseRequest(
        getStore("readwrite").delete(id)
    );
}

async function clearCharacters() {
    return databaseRequest(
        getStore("readwrite").clear()
    );
}

// --------------------------------------------------
// M1 DATA MIGRATION
// --------------------------------------------------

async function migrateOldCharacters() {
    const oldData = localStorage.getItem(STORAGE_KEYS.characters);

    if (!oldData) return;

    let characters;

    try {
        characters = JSON.parse(oldData);
    } catch {
        return;
    }

    if (!Array.isArray(characters)) return;

    const existing = await getAllCharacters();
    const existingIds = new Set(existing.map(item => item.id));

    for (const oldCharacter of characters) {
        if (!oldCharacter.id || existingIds.has(oldCharacter.id)) {
            continue;
        }

        let image = null;
        let imageType = null;

        if (oldCharacter.image) {
            try {
                const response = await fetch(oldCharacter.image);
                const blob = await response.blob();

                if (
                    blob.size <= MAX_IMAGE_SIZE &&
                    ALLOWED_IMAGE_TYPES.includes(blob.type)
                ) {
                    image = blob;
                    imageType = blob.type;
                }
            } catch {
                // Preserve the character even if its old image cannot migrate.
            }
        }

        await saveCharacter({
            id: oldCharacter.id,
            name: oldCharacter.name || "Unnamed Character",
            description: (oldCharacter.description || "").slice(
                0,
                MAX_DESCRIPTION
            ),
            firstMessage: oldCharacter.firstMessage || "",
            image,
            imageType,
            imageName: null,
            createdAt: oldCharacter.createdAt || new Date().toISOString(),
            updatedAt: new Date().toISOString()
        });
    }

    // Only remove old data after successful migration.
    const migrated = await getAllCharacters();

    if (characters.every(character =>
        migrated.some(item => item.id === character.id)
    )) {
        localStorage.removeItem(STORAGE_KEYS.characters);
    }
}

// --------------------------------------------------
// IMAGE HANDLING
// --------------------------------------------------

function clearImagePreview() {
    const preview = document.getElementById("image-preview");

    if (!preview) return;

    if (currentImageURL) {
        URL.revokeObjectURL(currentImageURL);
        currentImageURL = null;
    }

    preview.replaceChildren();

    const label = document.createElement("span");
    label.textContent = "Image preview";

    preview.appendChild(label);
}

function displayImagePreview(blob) {
    const preview = document.getElementById("image-preview");

    if (!preview) return;

    clearImagePreview();

    if (!blob) return;

    currentImageURL = URL.createObjectURL(blob);

    const image = document.createElement("img");
    image.src = currentImageURL;
    image.alt = "Character image preview";

    preview.replaceChildren(image);
}

function validateImage(file) {
    if (!file) return null;

    if (!ALLOWED_IMAGE_TYPES.includes(file.type)) {
        throw new Error(
            "Unsupported image format. Use PNG, JPEG, WebP, or GIF."
        );
    }

    if (file.size > MAX_IMAGE_SIZE) {
        throw new Error("Images cannot exceed 5 MB.");
    }

    return file;
}

// --------------------------------------------------
// NAVIGATION
// --------------------------------------------------

function initializeNavigation() {
    const toggle = document.querySelector(".menu-toggle");
    const navigation = document.querySelector(".navigation");

    if (!toggle || !navigation) return;

    toggle.addEventListener("click", () => {
        const isOpen = navigation.classList.toggle("open");
        toggle.setAttribute("aria-expanded", String(isOpen));
    });
}

// --------------------------------------------------
// DASHBOARD
// --------------------------------------------------

async function updateDashboard() {
    const characters = await getAllCharacters();

    const characterCount = document.getElementById("character-count");
    const settingsCharacters = document.getElementById(
        "settings-character-count"
    );

    const conversationCount = document.getElementById(
        "conversation-count"
    );

    const settingsConversations = document.getElementById(
        "settings-conversation-count"
    );

    if (characterCount) {
        characterCount.textContent = characters.length;
    }

    if (settingsCharacters) {
        settingsCharacters.textContent = characters.length;
    }

    const conversations = JSON.parse(
        localStorage.getItem(STORAGE_KEYS.conversations) || "[]"
    );

    if (conversationCount) {
        conversationCount.textContent = conversations.length;
    }

    if (settingsConversations) {
        settingsConversations.textContent = conversations.length;
    }
}

// --------------------------------------------------
// CHARACTER CREATION AND EDITING
// --------------------------------------------------

function initializeCharacterEditor() {
    const form = document.getElementById("character-form");

    if (!form) return;

    const nameInput = document.getElementById("character-name");
    const messageInput = document.getElementById("character-message");
    const descriptionInput = document.getElementById(
        "character-description"
    );

    const imageInput = document.getElementById("character-image");
    const counter = document.getElementById("description-count");

    const submitButton = form.querySelector('button[type="submit"]');

    const parameters = new URLSearchParams(location.search);
    const editId = parameters.get("id");

    let existingCharacter = null;
    let imageChanged = false;

    async function initializeEditor() {
        if (editId) {
            existingCharacter = await getCharacter(editId);

            if (!existingCharacter) {
                alert("Character not found.");
                location.href = "characters.html";
                return;
            }

            document.title = "Edit Character - Roleplay Space";

            const heading = document.querySelector(".page-heading h1");
            if (heading) heading.textContent = "Edit Character";

            nameInput.value = existingCharacter.name;
            messageInput.value = existingCharacter.firstMessage || "";
            descriptionInput.value = existingCharacter.description || "";

            submitButton.textContent = "Save Changes";

            if (existingCharacter.image) {
                currentImage = existingCharacter.image;
                displayImagePreview(currentImage);
            }
        }
    }

    descriptionInput.addEventListener("input", () => {
        counter.textContent =
            `${descriptionInput.value.length} / ${MAX_DESCRIPTION}`;
    });

    imageInput.addEventListener("change", () => {
        const file = imageInput.files[0];

        if (!file) return;

        try {
            validateImage(file);
            currentImage = file;
            imageChanged = true;
            displayImagePreview(file);
        } catch (error) {
            alert(error.message);
            imageInput.value = "";
        }
    });

    form.addEventListener("submit", async event => {
        event.preventDefault();

        if (submitButton.disabled) return;

        const name = nameInput.value.trim();
        const description = descriptionInput.value.trim();

        if (!name) {
            alert("Please enter a character name.");
            return;
        }

        if (description.length > MAX_DESCRIPTION) {
            alert("Character descriptions cannot exceed 3,000 characters.");
            return;
        }

        submitButton.disabled = true;

        try {
            const now = new Date().toISOString();

            const character = {
                id: existingCharacter?.id || crypto.randomUUID(),
                name,
                description,
                firstMessage: messageInput.value.trim(),
                image: imageChanged ? currentImage : currentImage,
                imageType: currentImage?.type || null,
                imageName: currentImage?.name || null,
                createdAt: existingCharacter?.createdAt || now,
                updatedAt: now
            };

            await saveCharacter(character);

            location.href = "characters.html";

        } catch (error) {
            console.error(error);
            alert("Unable to save character. Check available browser storage.");
            submitButton.disabled = false;
        }
    });

    initializeEditor().catch(error => {
        console.error(error);
        alert("Unable to load the character editor.");
    });
}

// --------------------------------------------------
// CHARACTER COLLECTION
// --------------------------------------------------

async function initializeCharacterList() {
    const list = document.getElementById("character-list");
    const empty = document.getElementById("empty-characters");

    if (!list || !empty) return;

    const activeURLs = [];

    function cleanupImages() {
        activeURLs.forEach(url => URL.revokeObjectURL(url));
        activeURLs.length = 0;
    }

    async function render() {
        cleanupImages();

        const characters = await getAllCharacters();

        list.replaceChildren();
        empty.hidden = characters.length > 0;

        characters.sort((a, b) =>
            new Date(b.updatedAt || b.createdAt) -
            new Date(a.updatedAt || a.createdAt)
        );

        for (const character of characters) {
            const card = document.createElement("article");
            card.className = "character-card";

            if (character.image) {
                const image = document.createElement("img");
                const url = URL.createObjectURL(character.image);

                activeURLs.push(url);

                image.src = url;
                image.alt = character.name;

                card.appendChild(image);
            } else {
                const placeholder = document.createElement("div");
                placeholder.className = "character-placeholder";
                placeholder.textContent = "♙";

                card.appendChild(placeholder);
            }

            const content = document.createElement("div");
            content.className = "character-card-content";

            const title = document.createElement("h3");
            title.textContent = character.name;

            const description = document.createElement("p");
            description.textContent =
                character.description || "No description provided.";

            const firstMessage = document.createElement("p");
            firstMessage.className = "character-message-preview";

            firstMessage.textContent = character.firstMessage
                ? `First message: ${character.firstMessage}`
                : "Random opening message";

            const actions = document.createElement("div");
            actions.className = "character-card-actions";

            const editButton = document.createElement("a");
            editButton.className = "button primary";
            editButton.href =
                `create-character.html?id=${encodeURIComponent(character.id)}`;
            editButton.textContent = "Edit";

            const deleteButton = document.createElement("button");
            deleteButton.className = "button danger";
            deleteButton.textContent = "Delete";

            deleteButton.addEventListener("click", async () => {
                if (!confirm(`Permanently delete "${character.name}"?`)) {
                    return;
                }

                try {
                    await removeCharacter(character.id);
                    await render();
                    await updateDashboard();
                } catch (error) {
                    console.error(error);
                    alert("Unable to delete character.");
                }
            });

            actions.append(editButton, deleteButton);

            content.append(title, description, firstMessage, actions);
            card.appendChild(content);
            list.appendChild(card);
        }
    }

    await render();
}

// --------------------------------------------------
// SETTINGS
// --------------------------------------------------

function initializeSettings() {
    const clearButton = document.getElementById("clear-data");

    if (!clearButton) return;

    clearButton.addEventListener("click", async () => {
        const confirmed = confirm(
            "Delete all characters and conversations stored in this browser? This cannot be undone."
        );

        if (!confirmed) return;

        try {
            await clearCharacters();

            localStorage.removeItem(STORAGE_KEYS.characters);
            localStorage.removeItem(STORAGE_KEYS.conversations);

            await updateDashboard();

            alert("All local data has been deleted.");

        } catch (error) {
            console.error(error);
            alert("Unable to delete local data.");
        }
    });
}

// --------------------------------------------------
// APPLICATION INITIALIZATION
// --------------------------------------------------

document.addEventListener("DOMContentLoaded", async () => {
    initializeNavigation();

    try {
        await openDatabase();
        await migrateOldCharacters();

        initializeCharacterEditor();
        await initializeCharacterList();
        initializeSettings();

        await updateDashboard();

    } catch (error) {
        console.error("Roleplay Space initialization failed:", error);

        document.body.insertAdjacentHTML(
            "afterbegin",
            `<div class="error-banner">
                Unable to initialize character storage.
                Please use a browser with IndexedDB enabled.
            </div>`
        );
    }
});
